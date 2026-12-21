"""Deterministic evaluation of a trained PPO model on every held-out market.

Uses the same ``chronological_split`` as ``scripts/train.py`` so the eval set
is the most recent ``eval_frac`` of markets by ``end_date`` (no shuffling).

Reports per-market episode return (PnL in cash units) and a per-step Sharpe
computed on the concatenated per-step returns (reward / initial_cash), plus
the fraction of steps spent long.

Usage:
    python scripts/evaluate_holdout_20261129.py --model runs/x/final_model.zip \
        --extra-features logit_velocity_z --out-json runs/x/holdout.json
"""
from __future__ import annotations

import argparse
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--eval-frac", type=float, default=0.2)
    p.add_argument("--extra-features", type=str, nargs="*", default=[])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-json", type=Path, required=True)
    return p.parse_args(argv)


def _rollout(model: PPO, env: PolymarketDirectionalEnv, market_id: str) -> tuple[list[float], int]:
    obs, _ = env.reset(seed=0, options={"market_id": market_id})
    rewards: list[float] = []
    long_steps = 0
    max_steps = 100_000  # hard bound instead of an unbounded loop
    for _ in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(np.asarray(action).item()))
        rewards.append(float(reward))
        long_steps += int(info.get("position_tokens", 0.0) > 0.0)
        if terminated or truncated:
            break
    return rewards, long_steps


def _summarise(per_market: dict[str, float], step_rets: np.ndarray, long_frac: float) -> dict:
    returns = np.array(list(per_market.values()))
    sd = float(step_rets.std(ddof=1)) if step_rets.size > 1 else 0.0
    return {
        "n_markets": len(per_market),
        "mean_episode_return": float(returns.mean()),
        "median_episode_return": float(np.median(returns)),
        "total_return": float(returns.sum()),
        "hit_rate": float((returns > 0).mean()),
        "per_step_sharpe": float(step_rets.mean() / sd) if sd > 0 else 0.0,
        "long_frac": long_frac,
        "per_market": per_market,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = EnvConfig(seed=args.seed, extra_features=tuple(args.extra_features))
    loader = MarketLoader(args.data_dir / "markets.parquet", args.data_dir / "quant_sample.parquet")
    _, eval_ids = chronological_split(loader, cfg, eval_frac=args.eval_frac)
    env = PolymarketDirectionalEnv(config=cfg, feed=HistoricalFeed(loader, cfg), venue=SimulatedVenue())
    model = PPO.load(str(args.model), device="cpu")
    per_market: dict[str, float] = {}
    all_rets: list[float] = []
    long_total = 0
    for mid in eval_ids:
        rewards, long_steps = _rollout(model, env, mid)
        per_market[mid] = float(np.sum(rewards))
        all_rets.extend(r / cfg.initial_cash for r in rewards)
        long_total += long_steps
    loader.close()
    summary = _summarise(per_market, np.array(all_rets), long_total / max(len(all_rets), 1))
    assert summary["n_markets"] == len(eval_ids), "missing eval markets"
    args.out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_market"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
