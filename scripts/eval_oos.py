"""Deterministic out-of-sample evaluation of a trained PPO model.

Runs one episode per held-out (chronologically latest) market and reports
per-episode return, cross-sectional Sharpe and mean per-step Sharpe.

Usage:
    python scripts/eval_oos.py --model runs/x/final_model.zip --data-dir data/ \
        --extra-features logit_flow_z --out-json runs/x/oos.json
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--eval-frac", type=float, default=0.2)
    p.add_argument("--lookback", type=int, default=32)
    p.add_argument("--extra-features", type=str, nargs="*", default=[])
    p.add_argument("--out-json", type=Path, required=True)
    return p.parse_args(argv)


def _run_episode(model: PPO, env: PolymarketDirectionalEnv, market_id: str) -> np.ndarray:
    obs, _ = env.reset(options={"market_id": market_id})
    rewards: list[float] = []
    for _ in range(100_000):  # bounded: episodes are finite (<= n_bars)
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(int(np.asarray(action).item()))
        rewards.append(float(reward))
        if terminated or truncated:
            break
    return np.asarray(rewards, dtype=np.float64)


def _summarise(per_ep: list[np.ndarray], initial_cash: float) -> dict:
    ep_ret = np.array([r.sum() / initial_cash for r in per_ep])
    step_sharpe = [r.mean() / r.std() if r.std() > 0 else 0.0 for r in per_ep]
    sd = ep_ret.std(ddof=1) if len(ep_ret) > 1 else 0.0
    return {
        "n_episodes": len(per_ep),
        "mean_return": float(ep_ret.mean()),
        "median_return": float(np.median(ep_ret)),
        "hit_rate": float((ep_ret > 0).mean()),
        "xsec_sharpe": float(ep_ret.mean() / sd) if sd > 0 else 0.0,
        "mean_step_sharpe": float(np.mean(step_sharpe)),
        "episode_returns": ep_ret.round(6).tolist(),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = EnvConfig(lookback=args.lookback, extra_features=tuple(args.extra_features))
    loader = MarketLoader(args.data_dir / "markets.parquet", args.data_dir / "quant_sample.parquet")
    _, eval_ids = chronological_split(loader, cfg, eval_frac=args.eval_frac)
    env = PolymarketDirectionalEnv(config=cfg, feed=HistoricalFeed(loader, cfg), venue=SimulatedVenue())
    model = PPO.load(str(args.model), device="cpu")
    per_ep = [_run_episode(model, env, mid) for mid in eval_ids]
    summary = _summarise(per_ep, cfg.initial_cash)
    summary["eval_market_ids"] = eval_ids
    args.out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "episode_returns"}, indent=2))
    loader.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
