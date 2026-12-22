"""Score both arms of the logit_channel_position A/B on one split.

One deterministic episode per market, seed and fee level, with buy-and-hold as a
reference. Intervals resample markets after averaging the seeds of an arm.

    python scripts/channel_eval_20261222.py --split test --out test.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from polymarket_gym import spaces
from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.feed import HistoricalFeed

FEATURE = "logit_channel_position"
FEES = (10.0, 100.0)
_compute_block = spaces._extra_features_block
_cache: dict = {}


def _cached_block(history: list, cfg: EnvConfig) -> np.ndarray:
    """The block depends only on the bars, so models and fee levels can share it."""
    key = len(history)
    if key not in _cache:
        _cache[key] = _compute_block(history, cfg)
    return _cache[key]


def rollout(model, env: PolymarketDirectionalEnv, market_id: str) -> tuple[dict, pd.Series]:
    """Play one market. Returns summary numbers and profit per calendar day."""
    obs, info = env.reset(seed=0, options={"market_id": market_id})
    pvs, stamps, fills, held = [env.cfg.initial_cash], [], 0, 0
    for _ in range(int(info["n_bars"]) + 1):  # bounded: one step per bar + settlement
        action = 2 if model is None else int(model.predict(obs, deterministic=True)[0])
        obs, _, term, trunc, info = env.step(action)
        stamps.append(env.feed.history()[-1].ts)
        pvs.append(float(info["pv"]))
        fills += int(info.get("last_fill_price") is not None)
        held += int(info["position_tokens"] > 0)
        if term or trunc:
            break
    assert term, f"episode for {market_id} did not settle"
    pnl = pd.Series(np.diff(pvs), index=pd.DatetimeIndex(stamps).floor("D"))
    row = {"ret": pvs[-1] - 1.0, "fills": fills, "exposure": held / len(stamps)}
    return row, pnl.groupby(level=0).sum()


def score_markets(job: tuple[Path, list[str], list[int], Path]) -> tuple[list, dict]:
    root, market_ids, seeds, runs = job
    torch.set_num_threads(1)
    spaces._extra_features_block = _cached_block
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    models: dict = {("hold", 0): None}
    for arm in ("base", "cand"):
        for s in seeds:
            models[arm, s] = PPO.load(runs / f"channel_{arm}_s{s}/final_model.zip", device="cpu")
    envs = {}
    for fee in FEES:
        for arm in ("hold", "base", "cand"):
            extra = (FEATURE,) if arm == "cand" else ()
            cfg = EnvConfig(initial_cash=1.0, fee_bps=fee, extra_features=extra, mask_clock=True)
            envs[arm, fee] = PolymarketDirectionalEnv(cfg, HistoricalFeed(loader, cfg))
    rows, daily = [], {}
    for mid in market_ids:
        _cache.clear()
        for (arm, seed), model in models.items():
            for fee in FEES:
                row, pnl = rollout(model, envs[arm, fee], mid)
                rows.append({"market": mid, "arm": arm, "seed": seed, "fee": fee, **row})
                daily[arm, seed, fee, mid] = pnl
    loader.close()
    return rows, daily


def sharpe(x: np.ndarray, axis: int = -1) -> np.ndarray:
    sd = x.std(axis=axis)
    return np.where(sd > 1e-12, x.mean(axis=axis) / np.where(sd > 1e-12, sd, 1.0), 0.0)


def ci(x: np.ndarray) -> list[float]:
    return np.percentile(x, [2.5, 97.5]).round(4).tolist()


def summarise(rows: pd.DataFrame, daily: dict, fee: float) -> dict:
    """Per-run table, and candidate minus baseline with market-bootstrap intervals."""
    d = rows[rows["fee"] == fee]
    markets = sorted(d["market"].unique())
    days = pd.date_range(min(p.index[0] for p in daily.values()),
                         max(p.index[-1] for p in daily.values()), freq="D")
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(markets), (5000, len(markets)))
    weights = np.stack([np.bincount(p, minlength=len(markets)) for p in pick])
    res: dict = {"runs": {}}
    rets: dict = {"base": [], "cand": []}
    port: dict = {"base": [], "cand": []}
    for (arm, seed), g in d.groupby(["arm", "seed"]):
        g = g.set_index("market").loc[markets]
        ret = g["ret"].to_numpy()
        pnl = np.stack([daily[arm, seed, fee, m].reindex(days, fill_value=0.0) for m in markets])
        res["runs"][f"{arm}_s{seed}"] = {
            "mean_ret": round(ret.mean(), 4), "mean_ret_ci95": ci(ret[pick].mean(1)),
            "median_ret": round(float(np.median(ret)), 4), "sd_ret": round(ret.std(), 4),
            "sharpe_markets": round(float(sharpe(ret)), 4),
            "sharpe_daily_ann": round(float(sharpe(pnl.sum(0)) * np.sqrt(365)), 3),
            "fills": round(g["fills"].mean(), 2), "exposure": round(g["exposure"].mean(), 3),
            "top_market_share_of_gain": round(float(ret.max() / max(ret.clip(0).sum(), 1e-9)), 3),
        }
        if arm in rets:
            rets[arm].append(ret)
            port[arm].append(pnl)
    mean = {a: np.mean(v, axis=0) for a, v in rets.items()}
    diff = mean["cand"] - mean["base"]
    res["cand_minus_base_mean_ret"] = [round(diff.mean(), 4), ci(diff[pick].mean(1))]
    boot = {a: np.mean([sharpe(r[pick]) for r in v], axis=0) for a, v in rets.items()}
    gap = [float(sharpe(c) - sharpe(b)) for c, b in zip(rets["cand"], rets["base"], strict=True)]
    res["cand_minus_base_sharpe_markets"] = [round(np.mean(gap), 4), ci(boot["cand"] - boot["base"])]
    res["sharpe_gap_by_seed"] = np.round(gap, 4).tolist()
    ann = {a: [sharpe(weights @ p) * np.sqrt(365) for p in v] for a, v in port.items()}
    point = {a: np.mean([sharpe(p.sum(0)) for p in v]) * np.sqrt(365) for a, v in port.items()}
    res["cand_minus_base_sharpe_daily_ann"] = [
        round(point["cand"] - point["base"], 3),
        ci(np.mean(ann["cand"], axis=0) - np.mean(ann["base"], axis=0)),
    ]
    return res


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("data/real"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--limit", type=int, default=None, help="use only the first N markets")
    a = p.parse_args()
    root = a.root / ("test" if a.split == "test" else "dev")
    meta = pd.read_parquet(root / "markets.parquet")
    ids = sorted(meta.loc[meta["split"] == a.split, "market_id"])[: a.limit]
    jobs = [(root, ids[i::16], a.seeds, a.runs) for i in range(min(16, len(ids)))]
    rows, daily = [], {}
    with ProcessPoolExecutor(4) as pool:
        for r, d in pool.map(score_markets, jobs):
            rows += r
            daily |= d
    df = pd.DataFrame(rows)
    df.to_csv(a.out.with_suffix(".csv"), index=False, float_format="%.6g")
    res = {"split": a.split, "n_markets": len(ids)}
    res |= {f"fee_{int(f)}bps": summarise(df, daily, f) for f in FEES}
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
