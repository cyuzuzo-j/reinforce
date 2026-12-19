"""Deterministic out-of-sample backtest of a trained PPO policy.

Replays every market in the chronological *eval* partition once (no
shuffling, no overlap with train markets) and reports:
  * mean / median episode return (final PV / initial cash - 1)
  * cross-market Sharpe: mean(episode return) / std(episode return)
  * pooled per-bar Sharpe of PV returns
  * reference: same stats for a constant "always long YES" policy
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


def _run_episode(env, market_id: str, act) -> np.ndarray:
    obs, _ = env.reset(seed=0, options={"market_id": market_id})
    pv = [float(env.cfg.initial_cash)]
    for _ in range(100_000):  # hard bound instead of an unbounded while-loop
        obs, reward, term, trunc, _info = env.step(act(obs))
        pv.append(pv[-1] + reward)
        if term or trunc:
            break
    return np.asarray(pv, dtype=np.float64)


def _stats(curves: list[np.ndarray]) -> dict:
    ep_ret = np.array([c[-1] / c[0] - 1.0 for c in curves])
    bar_ret = np.concatenate([np.diff(c) / c[:-1] for c in curves])
    sd_ep, sd_bar = ep_ret.std(ddof=1), bar_ret.std(ddof=1)
    return {
        "n_markets": len(curves),
        "mean_return": float(ep_ret.mean()),
        "median_return": float(np.median(ep_ret)),
        "market_sharpe": float(ep_ret.mean() / sd_ep) if sd_ep > 0 else 0.0,
        "bar_sharpe": float(bar_ret.mean() / sd_bar) if sd_bar > 0 else 0.0,
        "hit_rate": float((ep_ret > 0).mean()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--extra-features", nargs="*", default=[])
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)
    cfg = EnvConfig(seed=0, extra_features=tuple(args.extra_features))
    loader = MarketLoader(args.data_dir / "markets.parquet", args.data_dir / "quant_sample.parquet")
    _, eval_ids = chronological_split(loader, cfg, eval_frac=0.2)
    env = PolymarketDirectionalEnv(config=cfg, feed=HistoricalFeed(loader, cfg), venue=SimulatedVenue())
    model = PPO.load(str(args.model), device="cpu")

    def policy(obs):
        return int(model.predict(obs, deterministic=True)[0])

    res = {
        "policy": _stats([_run_episode(env, m, policy) for m in eval_ids]),
        "always_long": _stats([_run_episode(env, m, lambda _o: 2) for m in eval_ids]),
    }
    args.out_json.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
