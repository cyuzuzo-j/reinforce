"""Deterministic OOS evaluation over every held-out (chronologically last) market."""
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


def main(run_dir: str, extra: str) -> None:
    data = Path("data")
    cfg = EnvConfig(seed=0, extra_features=tuple(x for x in extra.split(",") if x))
    loader = MarketLoader(data / "markets.parquet", data / "quant_sample.parquet")
    _, eval_ids = chronological_split(loader, cfg, eval_frac=0.2)
    env = PolymarketDirectionalEnv(config=cfg, feed=HistoricalFeed(loader, cfg), venue=SimulatedVenue())
    model = PPO.load(str(Path(run_dir) / "final_model.zip"), device="cpu")
    rets, sharpes, trades = [], [], []
    for mid in eval_ids:
        obs, _ = env.reset(seed=0, options={"market_id": mid})
        pv = [cfg.initial_cash]
        n_trades, done, prev_pos = 0, False, 0.0
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(int(a))
            pv.append(pv[-1] + r)
            pos = info.get("position_tokens", 0.0)
            n_trades += int((pos > 0) != (prev_pos > 0))
            prev_pos = pos
            done = term or trunc
        pv = np.asarray(pv)
        step_ret = np.diff(pv) / pv[:-1]
        rets.append(pv[-1] / pv[0] - 1.0)
        sd = step_ret.std()
        sharpes.append(0.0 if sd < 1e-12 else step_ret.mean() / sd * np.sqrt(len(step_ret)))
        trades.append(n_trades)
    out = {
        "run": run_dir,
        "n_eval_markets": len(eval_ids),
        "mean_return": float(np.mean(rets)),
        "median_return": float(np.median(rets)),
        "mean_episode_sharpe": float(np.mean(sharpes)),
        "mean_trades": float(np.mean(trades)),
        "frac_markets_traded": float(np.mean(np.asarray(trades) > 0)),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
