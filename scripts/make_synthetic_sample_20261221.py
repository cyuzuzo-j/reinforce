"""Write a seeded synthetic Polymarket-like sample for offline pipeline validation.

Used when the HuggingFace dataset host is unreachable. Each market is a
random walk in log-odds space with a weak drift toward its (random) resolved
outcome; USD volume is lognormal with sparse bursts and dead stretches.
Volume and price are generated *independently* so the generator does not
hand any volume-based feature a free edge.

Usage:
    python scripts/make_synthetic_sample_20261221.py --out data/ --n-markets 40 --days 6
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _market_trades(mid: str, start: pd.Timestamp, n_min: int, yes: bool, rng) -> pd.DataFrame:
    drift = (1.0 if yes else -1.0) * rng.uniform(0.0, 4.0) / n_min
    logit = rng.normal(0.0, 1.0) + np.cumsum(rng.normal(drift, 0.02, n_min))
    price = np.clip(1.0 / (1.0 + np.exp(-logit)), 0.01, 0.99)
    usd = rng.lognormal(3.0, 1.0, n_min)
    usd *= np.where(rng.uniform(size=n_min) < 0.01, 20.0, 1.0)
    keep = rng.uniform(size=n_min) < 0.35  # ~65 % of minutes have no trade
    ts = pd.date_range(start, periods=n_min, freq="1min", tz="UTC")
    return pd.DataFrame(
        {
            "datetime": ts[keep],
            "market_id": mid,
            "price": price[keep],
            "usd_amount": usd[keep],
            "token_amount": usd[keep] / price[keep],
        }
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--n-markets", type=int, default=40)
    p.add_argument("--days", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    base = pd.Timestamp("2024-01-01", tz="UTC")
    n_min = args.days * 24 * 60
    metas, trades = [], []
    for i in range(args.n_markets):
        start = base + pd.Timedelta(days=i)  # staggered -> distinct end dates
        yes = bool(rng.uniform() < 0.5)
        mid = f"syn-{i:03d}"
        trades.append(_market_trades(mid, start, n_min, yes, rng))
        metas.append(
            {
                "market_id": mid,
                "question": f"Synthetic market {i}?",
                "end_date": start + pd.Timedelta(minutes=n_min),
                "closed": True,
                "outcome_prices": '["1", "0"]' if yes else '["0", "1"]',
            }
        )
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metas).to_parquet(args.out / "markets.parquet")
    pd.concat(trades, ignore_index=True).to_parquet(args.out / "quant_sample.parquet")
    print(f"wrote {args.n_markets} markets to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
