"""Where do the simulated profits come from? Trade-level audit on validation markets.

Replays the trained policies under the default venue and under a strict one, which
does not fill in bars without trades, buys at the bar high and sells at the low.

    python scripts/channel_fill_audit_20261222.py --out fill_audit.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import channel_eval_20261222 as ev
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from polymarket_gym import spaces
from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.execution import FillResult, SimulatedVenue
from polymarket_gym.feed import HistoricalFeed

ROOT = Path("data/real/dev")
SEEDS = range(5)


class StrictVenue(SimulatedVenue):
    """Fill only in bars that traded, at the worst price printed in the bar."""

    def submit(self, action, next_bar, position_tokens, cash, cfg):
        if next_bar.n_trades == 0:
            return FillResult.noop()
        worst = next_bar.high if action == 2 else next_bar.low
        return super().submit(action, replace(next_bar, open=worst), position_tokens, cash, cfg)


def trades(model, env: PolymarketDirectionalEnv, market_id: str) -> list[dict]:
    """One row per round trip (exit by sale or by settlement)."""
    obs, info = env.reset(seed=0, options={"market_id": market_id})
    rows, entry, done = [], None, False
    for _ in range(int(info["n_bars"]) + 1):  # bounded: one step per bar + settlement
        held, cash = env._position_tokens, env._cash
        obs, _, done, _, info = env.step(int(model.predict(obs, deterministic=True)[0]))
        now = info["position_tokens"]
        if held == 0 and now > 0:
            bar = env.feed.history()[-1]
            entry = {"entry": info["last_fill_price"], "stale": bar.n_trades == 0, "cost": cash}
        elif held > 0 and now == 0:
            pnl = info["cash"] - entry["cost"]
            rows.append({**entry, "pnl": pnl, "settled": done})
        if done:
            break
    assert done, f"episode for {market_id} did not settle"
    return rows


def job(ids: list[str]) -> pd.DataFrame:
    torch.set_num_threads(1)
    spaces._extra_features_block = ev._cached_block
    loader = MarketLoader(ROOT / "markets.parquet", ROOT / "quant_sample.parquet")
    models = {(a, s): PPO.load(f"runs/channel_{a}_s{s}/final_model.zip", device="cpu")
              for a in ("base", "cand") for s in SEEDS}
    out = []
    for mid in ids:
        ev._cache.clear()
        for (arm, seed), model in models.items():
            extra = (ev.FEATURE,) if arm == "cand" else ()
            cfg = EnvConfig(initial_cash=1.0, extra_features=extra, mask_clock=True)
            for label, venue in (("default", SimulatedVenue()), ("strict", StrictVenue())):
                env = PolymarketDirectionalEnv(cfg, HistoricalFeed(loader, cfg), venue)
                tag = {"market": mid, "arm": arm, "seed": seed, "venue": label}
                out += [{**tag, **t} for t in trades(model, env, mid)]
    loader.close()
    return pd.DataFrame(out)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    meta = pd.read_parquet(ROOT / "markets.parquet")
    ids = sorted(meta.loc[meta["split"] == "val", "market_id"])
    with ProcessPoolExecutor(4) as pool:
        t = pd.concat(pool.map(job, [ids[i::16] for i in range(16)]), ignore_index=True)
    t.to_csv(a.out.with_suffix(".csv"), index=False, float_format="%.6g")
    index = pd.MultiIndex.from_product([ids, ["base", "cand"], SEEDS, ["default", "strict"]],
                                       names=["market", "arm", "seed", "venue"])
    ret = t.groupby(index.names)["pnl"].sum().reindex(index, fill_value=0.0)
    res: dict = {"mean_ret_by_seed": {
        f"{v}_{arm}": ret.xs((arm, v), level=("arm", "venue")).groupby("seed").mean()
        .round(4).tolist() for v in ("default", "strict") for arm in ("base", "cand")}}
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(ids), (5000, len(ids)))
    for v in ("default", "strict"):
        m = ret.xs(v, level="venue").groupby(["arm", "market"]).mean()
        d = (m["cand"] - m["base"]).to_numpy()
        res[f"{v}_cand_minus_base"] = [round(d.mean(), 4), ev.ci(d[pick].mean(1))]
        for arm in ("base", "cand"):
            g = t[(t["venue"] == v) & (t["arm"] == arm)]
            total = g["pnl"].sum()
            res[f"{v}_{arm}_trades"] = {
                "n": len(g), "total_pnl": round(total, 2),
                "pnl_entry_below_5c": round(g.loc[g["entry"] < 0.05, "pnl"].sum(), 2),
                "pnl_stale_entry": round(g.loc[g["stale"], "pnl"].sum(), 2),
                "stale_entry_share": round(g["stale"].mean(), 3),
                "median_entry": round(g["entry"].median(), 4),
            }
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
