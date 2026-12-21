"""Deterministic out-of-sample evaluation of a trained PPO model.

Rolls the policy once over every held-out market from ``chronological_split``
(no shuffling; latest markets are eval) and reports return / Sharpe stats.
Optionally reports the rank IC of a registered feature vs. next-bar logit
return on the *train* markets only.

Usage:
    python scripts/ab_eval.py --run-dir runs/feat_s0 --extra-features logit_vwap_pressure
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.execution import SimulatedVenue
from polymarket_gym.features import get
from polymarket_gym.feed import HistoricalFeed
from polymarket_gym.training.splits import chronological_split


def _rollout(model: PPO, env: PolymarketDirectionalEnv, market_id: str) -> dict:
    obs, info = env.reset(seed=0, options={"market_id": market_id})
    pvs, trades, last = [env.cfg.initial_cash], 0, 1
    for _ in range(int(info["n_bars"]) + 1):  # bounded: one step per bar + settlement
        action = int(model.predict(obs, deterministic=True)[0])
        trades += int(action != 1 and action != last)
        last = action if action != 1 else last
        obs, _, term, trunc, info = env.step(action)
        pvs.append(float(info["pv"]))
        if term or trunc:
            break
    rets = np.diff(np.asarray(pvs)) / np.asarray(pvs[:-1])
    sd = rets.std()
    sharpe = float(rets.mean() / sd * np.sqrt(len(rets))) if sd > 1e-12 else 0.0
    return {"ret": pvs[-1] / pvs[0] - 1.0, "sharpe": sharpe, "trades": trades}


def _feature_ic(loader: MarketLoader, ids: list[str], cfg: EnvConfig, name: str) -> float:
    feat, xs, ys = get(name), [], []
    for mid in ids:
        meta = loader.load_meta(mid)
        bars = build_bars(loader.load_trades(mid), cfg.bar_size, meta["end_date"])
        out = feat.apply(bars.copy(), bars)
        p = bars["close"].clip(1e-4, 1 - 1e-4)
        fwd = np.log(p / (1 - p)).diff().shift(-1)  # next-bar logit return (target)
        valid = fwd.notna()
        xs.append(out.loc[valid, name])
        ys.append(fwd[valid])
    x, y = pd.concat(xs), pd.concat(ys)
    return float(x.rank().corr(y.rank()))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--extra-features", nargs="*", default=[])
    p.add_argument("--ic-feature", type=str, default=None)
    args = p.parse_args()
    cfg = EnvConfig(extra_features=tuple(args.extra_features))
    mk, qt = args.data_dir / "markets.parquet", args.data_dir / "quant_sample.parquet"
    loader = MarketLoader(mk, qt)
    train_ids, eval_ids = chronological_split(loader, cfg, eval_frac=0.2)
    env = PolymarketDirectionalEnv(cfg, HistoricalFeed(loader, cfg), SimulatedVenue())
    model = PPO.load(str(args.run_dir / "final_model.zip"), device="cpu")
    rows = [_rollout(model, env, mid) for mid in eval_ids]
    df = pd.DataFrame(rows)
    summary = {
        "n_eval_markets": len(df),
        "mean_return": float(df["ret"].mean()),
        "median_return": float(df["ret"].median()),
        "mean_episode_sharpe": float(df["sharpe"].mean()),
        "mean_trades": float(df["trades"].mean()),
    }
    if args.ic_feature:
        summary["train_rank_ic"] = _feature_ic(loader, train_ids, cfg, args.ic_feature)
    loader.close()
    print(json.dumps(summary, indent=2))
    (args.run_dir / "ab_eval.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
