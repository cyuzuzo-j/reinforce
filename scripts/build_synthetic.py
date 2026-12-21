"""Generate a synthetic Polymarket-schema dataset when the HF dataset is unreachable.

Each market has a hidden outcome; the price follows a logit random walk with a
weak drift toward the outcome, and trade USD size is larger on moves toward the
outcome (informed flow). This is a *plumbing* dataset, not evidence of alpha.

Usage: python scripts/build_synthetic.py --n-markets 40 --out data/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _market_trades(mid: str, start: pd.Timestamp, rng: np.random.Generator, yes: bool):
    n = int(rng.integers(5 * 24 * 12, 9 * 24 * 12))  # ~5-9 days of 5-min trades
    ts = pd.date_range(start, periods=n, freq="5min", tz="UTC")
    drift = (1.0 if yes else -1.0) * rng.uniform(0.0, 0.004)
    steps = rng.normal(drift, 0.05, n)
    logit = np.log(rng.uniform(0.2, 0.8) / 0.8) + np.cumsum(steps)
    price = 1.0 / (1.0 + np.exp(-logit))
    informed = np.sign(steps) == (1.0 if yes else -1.0)
    usd = rng.lognormal(3.0, 1.0, n) * np.where(informed, 1.5, 1.0)
    trades = pd.DataFrame(
        {
            "datetime": ts,
            "market_id": mid,
            "price": np.clip(price, 0.01, 0.99),
            "usd_amount": usd,
        }
    )
    trades["token_amount"] = trades["usd_amount"] / trades["price"]
    return trades, ts[-1]


def build(n_markets: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    markets, trades = [], []
    for i in range(n_markets):
        mid = f"syn-{i:04d}"
        yes = bool(rng.random() < 0.5)
        start = pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(days=3 * i)
        t, end = _market_trades(mid, start, rng, yes)
        trades.append(t)
        payoff = '["1", "0"]' if yes else '["0", "1"]'
        markets.append((mid, f"Synthetic {i}?", end, True, payoff))
    cols = ["market_id", "question", "end_date", "closed", "outcome_prices"]
    return pd.DataFrame(markets, columns=cols), pd.concat(trades, ignore_index=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-markets", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("data"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    markets, trades = build(args.n_markets, args.seed)
    markets.to_parquet(args.out / "markets.parquet")
    trades.to_parquet(args.out / "quant_sample.parquet")
    print(f"wrote {len(markets)} markets, {len(trades)} trades to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
