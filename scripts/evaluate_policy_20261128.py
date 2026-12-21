"""Deterministic out-of-sample evaluation: total return and Sharpe per market.

Runs a trained PPO model once over every held-out market (the most recent
``eval_frac`` by end_date, identical to scripts/train.py's chronological
split) and reports per-episode return plus a per-bar Sharpe ratio of the
portfolio-value returns (not annualised; bars are the env's bar size).

Usage:
    python scripts/evaluate_policy_20261128.py --model runs/x/final_model.zip \
        --data-dir data --extra-features logit_momentum_z_20261128 signed_flow_z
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


def _rollout(model, env, market_id: str) -> np.ndarray:
    obs, _ = env.reset(options={"market_id": market_id})
    pvs = [env.cfg.initial_cash]
    done = False
    for _ in range(100_000):  # bounded; episodes are far shorter
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(int(action))
        pvs.append(float(info["pv"]))
        done = term or trunc
        if done:
            break
    assert done, f"episode for {market_id} did not terminate"
    return np.asarray(pvs, dtype=np.float64)


def _stats(pvs: np.ndarray) -> dict:
    rets = np.diff(pvs) / pvs[:-1]
    sd = rets.std(ddof=1) if rets.size > 1 else 0.0
    return {
        "total_return": float(pvs[-1] / pvs[0] - 1.0),
        "sharpe_per_bar": float(rets.mean() / sd) if sd > 1e-12 else 0.0,
        "n_bars": int(rets.size),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--lookback", type=int, default=32)
    p.add_argument("--min-bars-per-episode", type=int, default=64)
    p.add_argument("--eval-frac", type=float, default=0.2)
    p.add_argument("--extra-features", nargs="*", default=[])
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args(argv)
    cfg = EnvConfig(
        lookback=args.lookback,
        min_bars_per_episode=args.min_bars_per_episode,
        extra_features=tuple(args.extra_features),
    )
    loader = MarketLoader(args.data_dir / "markets.parquet", args.data_dir / "quant_sample.parquet")
    _, eval_ids = chronological_split(loader, cfg, eval_frac=args.eval_frac)
    env = PolymarketDirectionalEnv(config=cfg, feed=HistoricalFeed(loader, cfg), venue=SimulatedVenue())
    model = PPO.load(str(args.model), device="cpu")
    per_market = {mid: _stats(_rollout(model, env, mid)) for mid in eval_ids}
    tr = np.array([m["total_return"] for m in per_market.values()])
    sh = np.array([m["sharpe_per_bar"] for m in per_market.values()])
    summary = {
        "n_markets": len(eval_ids),
        "mean_total_return": float(tr.mean()),
        "median_total_return": float(np.median(tr)),
        "mean_sharpe_per_bar": float(sh.mean()),
        "cross_market_sharpe": float(tr.mean() / tr.std(ddof=1)) if tr.size > 1 and tr.std() > 0 else 0.0,
        "per_market": per_market,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "per_market"}, indent=2))
    if args.out_json is not None:
        args.out_json.write_text(json.dumps(summary, indent=2))
    loader.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
