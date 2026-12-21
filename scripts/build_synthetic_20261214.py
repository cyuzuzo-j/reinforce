"""Write a synthetic Polymarket dataset in the exact ``MarketLoader`` schema.

Used when ``huggingface.co`` is unreachable (e.g. sandboxed CI). Each market is
a minute-level logit random walk with a weak bridge-like drift toward its
eventual outcome (prices converge at resolution, as real markets do). Trade
sizes are drawn independently of returns, so no volume/return alpha is planted.

Usage:
    python scripts/build_synthetic_20261214.py --n-markets 40 --days 6 --out data/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-markets", type=int, default=40)
    p.add_argument("--days", type=int, default=6)
    p.add_argument("--trades-per-hour", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("data"))
    return p.parse_args(argv)


def _market_trades(
    market_id: str, start: pd.Timestamp, n: int, yes: bool, rng: np.random.Generator
) -> pd.DataFrame:
    """Vectorised logit path: noise + drift that grows toward the resolution."""
    t = np.arange(n, dtype=float) / n
    target = 4.0 if yes else -4.0
    start_logit = rng.normal(0.0, 1.0)
    noise = np.cumsum(rng.normal(0.0, 0.06, n))
    logit = start_logit + (target - start_logit) * t**3 + noise * np.sqrt(1.0 - t)
    price = 1.0 / (1.0 + np.exp(-logit))
    step = pd.Timedelta(minutes=10)
    ts = start + step * np.sort(rng.choice(np.arange(n * 2), n, replace=False))
    usd = rng.lognormal(mean=4.0, sigma=1.0, size=n)
    return pd.DataFrame(
        {
            "datetime": ts,
            "market_id": market_id,
            "price": np.clip(price, 0.001, 0.999),
            "usd_amount": usd,
            "token_amount": usd / np.clip(price, 0.001, 0.999),
        }
    )


def build(n_markets: int, days: int, trades_per_hour: int, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2024-01-01", tz="UTC")
    n_trades = days * 24 * trades_per_hour // 2
    metas, trades = [], []
    for i in range(n_markets):
        mid = f"syn-{i:04d}"
        start = base + pd.Timedelta(days=int(i))
        yes = bool(rng.random() < 0.5)
        trades.append(_market_trades(mid, start, n_trades, yes, rng))
        metas.append(
            {
                "market_id": mid,
                "question": f"Synthetic market {i}?",
                "end_date": trades[-1]["datetime"].max() + pd.Timedelta(hours=1),
                "closed": True,
                "outcome_prices": '["1", "0"]' if yes else '["0", "1"]',
            }
        )
    return pd.DataFrame(metas), pd.concat(trades, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    markets, trades = build(args.n_markets, args.days, args.trades_per_hour, args.seed)
    assert markets["market_id"].is_unique, "duplicate market ids"
    assert not trades.isnull().any().any(), "NaN in synthetic trades"
    args.out.mkdir(parents=True, exist_ok=True)
    markets.to_parquet(args.out / "markets.parquet")
    trades.to_parquet(args.out / "quant_sample.parquet")
    print(f"wrote {len(markets)} markets / {len(trades)} trades to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
