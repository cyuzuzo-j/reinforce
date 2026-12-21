"""Build a synthetic Polymarket-schema dataset for offline pipeline validation.

Used when the HuggingFace dataset is unreachable. Writes
``<out>/markets.parquet`` and ``<out>/quant_sample.parquet`` in the schema that
``polymarket_gym.data.MarketLoader`` consumes.

Generator (per market, minute-level trades, log-odds space):
  * ``--null-frac`` of markets: i.i.d. Gaussian log-odds increments (no edge).
  * the rest: AR(1) increments with coefficient ``--phi`` (persistent
    information diffusion — the positive control for momentum features).
  * the market resolves YES iff the final log-odds is > 0.

THIS IS NOT REAL MARKET DATA. Results on it validate plumbing and whether a
feature *can* be exploited when the hypothesised structure exists.

Usage:
    python scripts/build_synthetic_20261129.py --n-markets 120 --out data/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-markets", type=int, default=120)
    p.add_argument("--hours", type=int, default=240, help="lifetime of each market")
    p.add_argument("--trades-per-hour", type=int, default=6)
    p.add_argument("--phi", type=float, default=0.97, help="AR(1) coef of trade-level increments")
    p.add_argument("--step", type=float, default=0.01, help="trade-level increment std")
    p.add_argument("--null-frac", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("data"))
    return p.parse_args(argv)


def _simulate_market(
    rng: np.random.Generator, n: int, phi: float, step: float
) -> np.ndarray:
    """Return a length-n log-odds path (vectorised AR(1), no Python loops).

    ``ewm(alpha=1-phi, adjust=False)`` computes y_t = phi*y_{t-1} + (1-phi)*e_t,
    so x = y / (1-phi) is the AR(1) x_t = phi*x_{t-1} + e_t. The sqrt(1-phi^2)
    factor keeps the stationary increment std equal to ``step``.
    """
    shocks = pd.Series(rng.normal(0.0, step, n))
    ar = shocks.ewm(alpha=1.0 - phi, adjust=False).mean().to_numpy() / (1.0 - phi)
    increments = ar * np.sqrt(1.0 - phi**2)
    start = rng.normal(0.0, 0.8)
    return start + np.cumsum(increments)


def _market_trades(
    market_id: str, start: pd.Timestamp, logit: np.ndarray, rng: np.random.Generator, freq: str
) -> pd.DataFrame:
    ts = pd.date_range(start, periods=len(logit), freq=freq, tz="UTC")
    price = 1.0 / (1.0 + np.exp(-logit))
    return pd.DataFrame(
        {
            "datetime": ts,
            "market_id": market_id,
            "price": np.clip(price, 0.001, 0.999),
            "usd_amount": rng.lognormal(3.0, 1.0, len(logit)),
            "token_amount": rng.lognormal(3.5, 1.0, len(logit)),
        }
    )


def build(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(args.seed)
    n = args.hours * args.trades_per_hour
    freq = f"{60 // args.trades_per_hour}min"
    base = pd.Timestamp("2024-01-01", tz="UTC")
    n_null = round(args.n_markets * args.null_frac)
    # Interleave null / persistent markets in time so the chronological split
    # gets both kinds in train and eval.
    is_null = (np.arange(args.n_markets) % 2 == 0) if args.null_frac == 0.5 else (
        rng.permutation(args.n_markets) < n_null
    )
    markets, trades = [], []
    for i in range(args.n_markets):
        phi = 0.0 if is_null[i] else args.phi
        logit = _simulate_market(rng, n, phi, args.step)
        start = base + pd.Timedelta(hours=12 * i)
        mid = f"syn-{i:04d}"
        trades.append(_market_trades(mid, start, logit, rng, freq))
        yes = bool(logit[-1] > 0)
        markets.append(
            {
                "market_id": mid,
                "question": f"synthetic {'null' if is_null[i] else 'ar1'} market {i}",
                "end_date": start + pd.Timedelta(hours=args.hours),
                "closed": True,
                "outcome_prices": '["1", "0"]' if yes else '["0", "1"]',
            }
        )
    return pd.DataFrame(markets), pd.concat(trades, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    markets, trades = build(args)
    assert markets["market_id"].is_unique, "duplicate market ids"
    assert trades["price"].between(0.0, 1.0).all(), "prices out of (0,1)"
    args.out.mkdir(parents=True, exist_ok=True)
    markets.to_parquet(args.out / "markets.parquet", index=False)
    trades.to_parquet(args.out / "quant_sample.parquet", index=False)
    print(f"wrote {len(markets)} markets / {len(trades)} trades to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
