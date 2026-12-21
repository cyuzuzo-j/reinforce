"""Deterministic out-of-sample evaluation of a trained PPO model.

Runs one episode per held-out (chronologically latest) market and reports the
mean episode return, the mean per-step Sharpe ratio, and the fraction of
profitable markets. Used to A/B a feature set against the baseline.

Usage:
    python scripts/ab_eval_20261203.py --model runs/x/final_model.zip --data-dir data \
        --extra-features logit_flow_z_20261203 --out-json runs/x/oos.json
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
from polymarket_gym.feed import HistoricalFeed
from polymarket_gym.training.splits import chronological_split


def run_episode(
    model: PPO, env: PolymarketDirectionalEnv, market_id: str
) -> np.ndarray:
    """Return the per-step reward vector for one deterministic episode."""
    obs, _ = env.reset(options={"market_id": market_id})
    rewards: list[float] = []
    max_steps = 100_000  # hard upper bound instead of an unbounded while-loop
    for _ in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(int(action))
        rewards.append(float(reward))
        if terminated or truncated:
            break
    return np.asarray(rewards, dtype=np.float64)


def summarize(per_market: dict[str, np.ndarray], initial_cash: float) -> dict:
    returns = np.array([r.sum() / initial_cash for r in per_market.values()])
    sharpes = [
        float(r.mean() / r.std() * np.sqrt(len(r))) if r.std() > 1e-12 else 0.0
        for r in per_market.values()
    ]
    return {
        "n_markets": len(per_market),
        "mean_return": float(returns.mean()),
        "median_return": float(np.median(returns)),
        "mean_episode_sharpe": float(np.mean(sharpes)),
        "hit_rate": float((returns > 0).mean()),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--extra-features", nargs="*", default=[])
    p.add_argument("--eval-frac", type=float, default=0.2)
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()
    cfg = EnvConfig(extra_features=tuple(args.extra_features))
    loader = MarketLoader(
        args.data_dir / "markets.parquet", args.data_dir / "quant_sample.parquet"
    )
    _, eval_ids = chronological_split(loader, cfg, eval_frac=args.eval_frac)
    env = PolymarketDirectionalEnv(config=cfg, feed=HistoricalFeed(loader, cfg))
    model = PPO.load(str(args.model))
    per_market = {mid: run_episode(model, env, mid) for mid in eval_ids}
    stats = summarize(per_market, cfg.initial_cash)
    args.out_json.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
