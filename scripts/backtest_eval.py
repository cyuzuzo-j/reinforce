"""Deterministic out-of-sample backtest of a trained PPO model.

Runs one episode per held-out market (chronological split, latest
``--eval-frac`` by end_date, no shuffling) and reports mean total return and
mean per-step Sharpe (non-annualised: mean / std of per-step simple returns).

Usage:
    python scripts/backtest_eval.py --data-dir data/ --model runs/x/final_model.zip \
        --extra-features logit_vwap_gap volume_confirmed_logit_mom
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
from polymarket_gym.feed import HistoricalFeed
from polymarket_gym.training.splits import chronological_split


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--eval-frac", type=float, default=0.2)
    p.add_argument("--lookback", type=int, default=32)
    p.add_argument("--extra-features", type=str, nargs="*", default=[])
    p.add_argument("--out-json", type=Path, default=None)
    return p.parse_args(argv)


def _run_episode(env: PolymarketDirectionalEnv, model: PPO, market_id: str) -> dict:
    obs, _ = env.reset(options={"market_id": market_id})
    pv_prev = env.cfg.initial_cash
    rets, buys = [], 0
    done = False
    while not done:  # bounded: the feed has a finite number of bars
        action, _ = model.predict(obs, deterministic=True)
        buys += int(action == 2)
        obs, reward, term, trunc, _ = env.step(int(action))
        rets.append(reward / pv_prev)
        pv_prev += reward
        done = term or trunc
    r = np.asarray(rets)
    sd = r.std()
    return {
        "market_id": market_id,
        "total_return": float(pv_prev / env.cfg.initial_cash - 1.0),
        "sharpe_step": float(r.mean() / sd) if sd > 1e-12 else 0.0,
        "n_steps": len(r),
        "buy_actions": buys,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = EnvConfig(lookback=args.lookback, extra_features=tuple(args.extra_features))
    markets = args.data_dir / "markets.parquet"
    quant = args.data_dir / "quant_sample.parquet"
    loader = MarketLoader(markets, quant)
    _, eval_ids = chronological_split(loader, cfg, eval_frac=args.eval_frac)
    env = PolymarketDirectionalEnv(config=cfg, feed=HistoricalFeed(loader, cfg))
    model = PPO.load(str(args.model), device="cpu")
    episodes = [_run_episode(env, model, mid) for mid in eval_ids]
    env.close()
    summary = {
        "n_eval_markets": len(episodes),
        "mean_total_return": float(np.mean([e["total_return"] for e in episodes])),
        "std_total_return": float(np.std([e["total_return"] for e in episodes])),
        "mean_sharpe_step": float(np.mean([e["sharpe_step"] for e in episodes])),
        "episodes": episodes,
    }
    text = json.dumps(summary, indent=2)
    if args.out_json is not None:
        args.out_json.write_text(text)
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
