"""Generate a synthetic dataset in the SII-WANGZJ Polymarket parquet schema.

Used when the real HF dataset is unreachable. Each market's mid-price is a
logit-space Brownian bridge from a random prior to the resolved outcome, so
prices converge to the payoff. Volume is independent of price moves (no
informed flow is planted), so any feature edge measured here is NOT alpha
evidence — this data exists to exercise the training pipeline end to end.

Usage:
    python scripts/make_synthetic_data.py --out data/ --n-markets 60
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--n-markets", type=int, default=60)
    p.add_argument("--days", type=int, default=6)
    p.add_argument("--trades-per-hour", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def _bridge_prices(rng: np.random.Generator, n: int, yes: bool) -> np.ndarray:
    """Logit Brownian bridge from logit(prior) to ±4 (≈ 0.018 / 0.982)."""
    start = rng.normal(0.0, 1.0)
    end = 4.0 if yes else -4.0
    walk = np.cumsum(rng.normal(0.0, 0.04, n))
    frac = np.linspace(0.0, 1.0, n)
    bridge = walk - frac * walk[-1]
    lo = start + frac * (end - start) + bridge
    return 1.0 / (1.0 + np.exp(-lo))


def _market_trades(
    rng: np.random.Generator, mid: str, start: pd.Timestamp, args: argparse.Namespace
) -> tuple[pd.DataFrame, bool]:
    n = args.days * 24 * args.trades_per_hour
    yes = bool(rng.random() < 0.5)
    mid_px = _bridge_prices(rng, n, yes)
    secs = np.sort(rng.uniform(0.0, args.days * 86_400.0, n))
    px = np.clip(mid_px + rng.normal(0.0, 0.004, n), 1e-3, 1 - 1e-3)
    tok = rng.lognormal(mean=4.0, sigma=1.0, size=n)
    trades = pd.DataFrame(
        {
            "datetime": start + pd.to_timedelta(secs, unit="s"),
            "market_id": mid,
            "price": px,
            "usd_amount": tok * px,
            "token_amount": tok,
        }
    )
    return trades, yes


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    base = pd.Timestamp("2024-01-01", tz="UTC")
    markets, trades = [], []
    for i in range(args.n_markets):
        mid = f"syn-{i:04d}"
        start = base + pd.Timedelta(hours=12 * i)  # staggered → chronological split
        df, yes = _market_trades(rng, mid, start, args)
        trades.append(df)
        markets.append(
            {
                "market_id": mid,
                "question": f"Synthetic market {i}?",
                "end_date": start + pd.Timedelta(days=args.days),
                "closed": True,
                "outcome_prices": '["1", "0"]' if yes else '["0", "1"]',
            }
        )
    pd.DataFrame(markets).to_parquet(args.out / "markets.parquet", index=False)
    pd.concat(trades, ignore_index=True).to_parquet(args.out / "quant_sample.parquet")
    print(f"wrote {args.n_markets} markets to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
