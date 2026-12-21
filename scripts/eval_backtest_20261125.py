"""Deterministic out-of-sample backtest of a trained PPO model on the eval split.

Runs one full episode per eval market (chronological split, no shuffling) and
reports per-episode return plus a bar-level Sharpe ratio of portfolio returns.

Usage:
    python scripts/eval_backtest_20261125.py --model runs/x/final_model.zip --data-dir data \
        [--extra-features logit_flow_z_20261125] --out-json runs/x/backtest.json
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

BARS_PER_YEAR = 24 * 365


def run_episode(model: PPO, env: PolymarketDirectionalEnv, market_id: str) -> dict:
    obs, _ = env.reset(seed=0, options={"market_id": market_id})
    pvs, actions = [env.cfg.initial_cash], []
    done = False
    for _ in range(100_000):  # bounded loop: episodes are far shorter than this
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(int(action))
        pvs.append(float(info["pv"]))
        actions.append(int(action))
        done = term or trunc
        if done:
            break
    assert done, f"episode for {market_id} did not terminate"
    pv = np.asarray(pvs)
    rets = np.diff(pv) / pv[:-1]
    assert np.isfinite(rets).all(), "non-finite portfolio returns"
    return {"market_id": market_id, "rets": rets, "actions": actions,
            "total_return": float(pv[-1] / pv[0] - 1.0)}


def summarise(episodes: list[dict]) -> dict:
    rets = np.concatenate([e["rets"] for e in episodes])
    sd = float(rets.std(ddof=1)) if rets.size > 1 else 0.0
    sharpe = float(rets.mean() / sd * np.sqrt(BARS_PER_YEAR)) if sd > 0 else 0.0
    totals = np.array([e["total_return"] for e in episodes])
    acts = np.concatenate([e["actions"] for e in episodes])
    return {
        "n_markets": len(episodes),
        "n_bars": int(rets.size),
        "sharpe_annualised": sharpe,
        "mean_episode_return": float(totals.mean()),
        "median_episode_return": float(np.median(totals)),
        "hit_rate": float((totals > 0).mean()),
        "action_freq": {str(a): float((acts == a).mean()) for a in (0, 1, 2)},
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--extra-features", nargs="*", default=[])
    p.add_argument("--lookback", type=int, default=32)
    p.add_argument("--eval-frac", type=float, default=0.2)
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args(argv)
    cfg = EnvConfig(lookback=args.lookback, extra_features=tuple(args.extra_features))
    loader = MarketLoader(args.data_dir / "markets.parquet", args.data_dir / "quant_sample.parquet")
    _, eval_ids = chronological_split(loader, cfg, eval_frac=args.eval_frac)
    env = PolymarketDirectionalEnv(config=cfg, feed=HistoricalFeed(loader, cfg))
    model = PPO.load(str(args.model), device="cpu")
    stats = summarise([run_episode(model, env, mid) for mid in eval_ids])
    args.out_json.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    loader.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
