"""Deterministic eval of final models on every chronologically held-out market."""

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

S = Path(sys.argv[1])
data = S / "data"
res = {}
for run in sorted((S / "runs").iterdir()):
    extra = (
        ("logit_return_z", "logit_flow_imbalance")
        if run.name.startswith("treatment")
        else ()
    )
    cfg = EnvConfig(lookback=32, min_bars_per_episode=64, extra_features=extra, seed=0)
    loader = MarketLoader(data / "markets.parquet", data / "quant_sample.parquet")
    _, eval_ids = chronological_split(loader, cfg, eval_frac=0.2)
    model = PPO.load(str(run / "final_model.zip"), device="cpu")
    env = PolymarketDirectionalEnv(cfg, HistoricalFeed(loader, cfg), SimulatedVenue())
    rets, sharpes, trades = [], [], []
    for mid in eval_ids:
        obs, _ = env.reset(options={"market_id": mid})
        done = False
        rs = []
        n = 0
        prev = None
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(int(a))
            done = term or trunc
            rs.append(r)
            n += int(prev is not None and int(a) != prev and int(a) != 1)
            prev = int(a)
        rs = np.array(rs) / cfg.initial_cash
        rets.append(rs.sum())
        sharpes.append(rs.mean() / rs.std() * np.sqrt(len(rs)) if rs.std() > 0 else 0.0)
        trades.append(n)
    res[run.name] = {
        "mean_return_pct": 100 * float(np.mean(rets)),
        "per_market_return_pct": [round(100 * x, 2) for x in rets],
        "mean_episode_sharpe": float(np.mean(sharpes)),
        "action_switches": trades,
    }
    loader.close()
print(json.dumps(res, indent=1))
