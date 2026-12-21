"""Deterministic held-out evaluation: one episode per eval market, fixed order.

Usage: python scripts/evaluate_holdout.py RUN_DIR [EXTRA_FEATURE ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.execution import SimulatedVenue
from polymarket_gym.feed import HistoricalFeed
from polymarket_gym.training.splits import chronological_split

data = Path("data")
run = Path(sys.argv[1])
extras = tuple(sys.argv[2:])
cfg = EnvConfig(seed=0, extra_features=extras)
loader = MarketLoader(data / "markets.parquet", data / "quant_sample.parquet")
_, eval_ids = chronological_split(loader, cfg, eval_frac=0.2)
env = PolymarketDirectionalEnv(config=cfg, feed=HistoricalFeed(loader, cfg), venue=SimulatedVenue())
out = {}
for ck in ("best_model", "final_model"):
    path = run / "ckpt" / "best_model.zip" if ck == "best_model" else run / "final_model.zip"
    model = PPO.load(str(path), device="cpu")
    rets, step_rets, trades = [], [], 0
    for mid in eval_ids:
        obs, _ = env.reset(options={"market_id": mid})
        pv0, pv_prev, done = cfg.initial_cash, cfg.initial_cash, False
        while not done:  # bounded by finite episode length
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(int(a))
            pv = info["pv"]
            step_rets.append(pv / pv_prev - 1.0)
            pv_prev = pv
            trades += int(info.get("fee_paid", 0.0) > 0)
            done = term or trunc
        rets.append(pv_prev / pv0 - 1.0)
    rets, sr = np.array(rets), np.array(step_rets)
    out[ck] = {
        "n_eval_markets": len(eval_ids),
        "mean_episode_return_pct": float(100 * rets.mean()),
        "episode_sharpe": float(rets.mean() / (rets.std(ddof=1) + 1e-12)),
        "hourly_sharpe_annualised": float(sr.mean() / (sr.std(ddof=1) + 1e-12) * np.sqrt(24 * 365)),
        "trades": trades,
    }
print(json.dumps(out))
