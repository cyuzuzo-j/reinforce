"""Build an offline synthetic Polymarket-shaped sample for smoke-scale training.

Used when huggingface.co is unreachable. Each market is a logit-space random
walk with heteroscedastic news shocks whose terminal YES payoff is drawn from
the final implied probability (so prices are calibrated, i.e. martingale-like).
No feature-specific alpha is planted: any edge a policy finds here is either
generic or spurious, and results MUST NOT be read as evidence of real alpha.

Usage:
    python scripts/build_synthetic_sample_20261128.py --n-markets 40 --out data/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _market_trades(mid: str, start: pd.Timestamp, hours: int, rng) -> tuple[pd.DataFrame, float]:
    n = hours * 6  # one trade per 10 minutes on average
    offsets = np.sort(rng.uniform(0, hours * 3600, n))
    ts = start + pd.to_timedelta(offsets, unit="s")
    shocks = rng.normal(0.0, 0.03, n) * np.where(rng.random(n) < 0.01, 15.0, 1.0)
    logit = rng.normal(0.0, 1.0) + np.cumsum(shocks)
    price = 1.0 / (1.0 + np.exp(-logit))
    yes = float(rng.random() < price[-1])
    usd = rng.lognormal(3.0, 1.2, n)
    trades = pd.DataFrame(
        {
            "datetime": ts,
            "market_id": mid,
            "price": price,
            "usd_amount": usd,
            "token_amount": usd / np.clip(price, 0.01, 0.99),
        }
    )
    return trades, yes


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-markets", type=int, default=40)
    p.add_argument("--hours", type=int, default=240)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("data"))
    args = p.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    base = pd.Timestamp("2024-01-01", tz="UTC")
    metas, frames = [], []
    for i in range(args.n_markets):
        start = base + pd.Timedelta(days=3 * i)  # staggered so end_date order is meaningful
        trades, yes = _market_trades(f"syn-{i:03d}", start, args.hours, rng)
        frames.append(trades)
        payoff = '["1", "0"]' if yes else '["0", "1"]'
        end = start + pd.Timedelta(hours=args.hours)
        metas.append((f"syn-{i:03d}", f"Synthetic market {i}?", end, True, payoff))
    markets = pd.DataFrame(
        metas, columns=["market_id", "question", "end_date", "closed", "outcome_prices"]
    )
    markets.to_parquet(args.out / "markets.parquet")
    pd.concat(frames, ignore_index=True).to_parquet(args.out / "quant_sample.parquet")
    print(f"wrote {len(markets)} markets to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
