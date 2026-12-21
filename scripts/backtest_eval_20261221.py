"""Deterministic backtest of a trained PPO model on the chronological hold-out.

Runs one episode per held-out market (no sampling, no shuffling) and reports
mean return, hit-rate and a per-step Sharpe ratio of portfolio log-returns.

Usage:
    python scripts/backtest_eval_20261221.py --run-dir runs/ab_treat_s0 \
        --extra-features logit_vwap_z signed_flow_imbalance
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


def _run_episode(model: PPO, env: PolymarketDirectionalEnv, market_id: str) -> tuple[np.ndarray, int]:
    obs, _ = env.reset(seed=0, options={"market_id": market_id})
    pvs = [env.cfg.initial_cash]
    trades, prev, done = 0, 1, False
    for _ in range(100_000):  # bounded loop: episodes are far shorter than this
        action, _ = model.predict(obs, deterministic=True)
        action = int(action)
        trades += int(action != 1 and action != prev)
        prev = action
        obs, _, term, trunc, info = env.step(action)
        pvs.append(info["pv"])
        done = term or trunc
        if done:
            break
    assert done, f"episode for {market_id} did not terminate"
    return np.asarray(pvs, dtype=float), trades


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--extra-features", nargs="*", default=[])
    p.add_argument("--eval-frac", type=float, default=0.2)
    args = p.parse_args(argv)

    cfg = EnvConfig(lookback=32, min_bars_per_episode=64, extra_features=tuple(args.extra_features))
    loader = MarketLoader(args.data_dir / "markets.parquet", args.data_dir / "quant_sample.parquet")
    _, eval_ids = chronological_split(loader, cfg, eval_frac=args.eval_frac)
    env = PolymarketDirectionalEnv(config=cfg, feed=HistoricalFeed(loader, cfg), venue=SimulatedVenue())
    model = PPO.load(str(args.run_dir / "final_model.zip"), device="cpu")

    rets, step_rets, n_trades = [], [], 0
    for mid in eval_ids:
        pvs, trades = _run_episode(model, env, mid)
        rets.append(pvs[-1] / pvs[0] - 1.0)
        step_rets.append(np.diff(np.log(np.clip(pvs, 1e-9, None))))
        n_trades += trades
    loader.close()
    sr = np.concatenate(step_rets)
    sd = sr.std(ddof=1) if sr.size > 1 else 0.0
    stats = {
        "run": args.run_dir.name,
        "n_markets": len(eval_ids),
        "mean_return": float(np.mean(rets)),
        "median_return": float(np.median(rets)),
        "hit_rate": float(np.mean(np.asarray(rets) > 0)),
        "per_step_sharpe": float(sr.mean() / sd) if sd > 0 else 0.0,
        "trades_per_market": n_trades / max(len(eval_ids), 1),
    }
    (args.run_dir / "backtest.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
