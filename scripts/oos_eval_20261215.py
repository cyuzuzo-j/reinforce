"""Deterministic out-of-sample evaluation of a trained PPO model.

Runs one episode per *chronologically held-out* market (newest ``eval_frac``)
and reports per-market return plus a Sharpe ratio of per-step portfolio
returns. Writes a JSON summary.

Usage:
    python scripts/oos_eval_20261215.py --model runs/x/final_model.zip --data-dir data_synth \
        --extra-features logit_momentum_z logit_efficiency_ratio --out runs/x/oos.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.execution import SimulatedVenue
from polymarket_gym.feed import HistoricalFeed
from polymarket_gym.training.splits import chronological_split


def run_episode(model: PPO, env: PolymarketDirectionalEnv, mid: str) -> dict:
    obs, _ = env.reset(seed=0, options={"market_id": mid})
    pvs = [env.cfg.initial_cash]
    trades, done = 0, False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(int(action))
        pvs.append(info["pv"])
        trades += int(info.get("fee_paid", 0.0) > 0.0)
        done = term or trunc
    pv = np.asarray(pvs)
    rets = np.diff(pv) / pv[:-1]
    sd = rets.std()
    sharpe = float(rets.mean() / sd * np.sqrt(len(rets))) if sd > 0 else 0.0
    return {"market": mid, "return": float(pv[-1] / pv[0] - 1.0),
            "sharpe_ep": sharpe, "n_trades": trades, "step_rets": rets.tolist()}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--extra-features", nargs="*", default=[])
    p.add_argument("--eval-frac", type=float, default=0.2)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cfg = EnvConfig(extra_features=tuple(a.extra_features))
    loader = MarketLoader(a.data_dir / "markets.parquet", a.data_dir / "quant_sample.parquet")
    _, eval_ids = chronological_split(loader, cfg, eval_frac=a.eval_frac)
    env = PolymarketDirectionalEnv(config=cfg, feed=HistoricalFeed(loader, cfg),
                                   venue=SimulatedVenue())
    model = PPO.load(str(a.model))
    eps = [run_episode(model, env, mid) for mid in eval_ids]
    pooled = np.concatenate([e.pop("step_rets") for e in eps])
    rets = np.array([e["return"] for e in eps])
    summary = {
        "n_markets": len(eps),
        "mean_return": float(rets.mean()),
        "median_return": float(np.median(rets)),
        "hit_rate": float((rets > 0).mean()),
        "pooled_step_sharpe": float(pooled.mean() / pooled.std()) if pooled.std() > 0 else 0.0,
        "mean_trades": float(np.mean([e["n_trades"] for e in eps])),
        "episodes": eps,
    }
    a.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
