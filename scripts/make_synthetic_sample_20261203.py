"""Generate a synthetic Polymarket-shaped sample when the HF dataset is unreachable.

Each market's YES price follows a logit random walk with a slow deterministic
drift toward its eventual outcome (information arriving over the market's
life). Trade sizes are drawn *independently* of price moves, so volume carries
no planted signal — a volume-weighted feature gets no free edge from the generator.

Usage:
    python scripts/make_synthetic_sample_20261203.py --out data/ --n-markets 40 --seed 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MINUTES_PER_DAY = 1440


def _market_trades(
    market_id: str, end: pd.Timestamp, days: int, yes: bool, rng
) -> pd.DataFrame:
    n = days * MINUTES_PER_DAY
    start = end - pd.Timedelta(minutes=n)
    drift = (2.5 if yes else -2.5) / n
    logit = rng.normal(0.0, 0.8) + np.cumsum(drift + rng.normal(0.0, 0.02, n))
    price = 1.0 / (1.0 + np.exp(-logit))
    keep = rng.random(n) < 0.6  # sparse, irregular trade arrivals
    usd = rng.lognormal(mean=3.5, sigma=1.0, size=n)
    ts = pd.date_range(start, periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(
        {
            "datetime": ts[keep],
            "market_id": market_id,
            "price": np.clip(price[keep], 0.01, 0.99),
            "usd_amount": usd[keep],
            "token_amount": usd[keep] / np.clip(price[keep], 0.01, 0.99),
        }
    )


def build(n_markets: int, days: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    base_end = pd.Timestamp("2025-01-01", tz="UTC")
    metas, trades = [], []
    for i in range(n_markets):
        mid = f"syn-{i:03d}"
        end = base_end + pd.Timedelta(days=2 * i)  # staggered for chronological split
        yes = bool(rng.random() < 0.5)
        trades.append(_market_trades(mid, end, days, yes, rng))
        metas.append(
            {
                "market_id": mid,
                "question": f"Synthetic market {i}?",
                "end_date": end,
                "closed": True,
                "outcome_prices": '["1", "0"]' if yes else '["0", "1"]',
                "volume": float(trades[-1]["usd_amount"].sum()),
            }
        )
    return pd.DataFrame(metas), pd.concat(trades, ignore_index=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--n-markets", type=int, default=40)
    p.add_argument("--days", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    markets, trades = build(args.n_markets, args.days, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    markets.to_parquet(args.out / "markets.parquet")
    trades.to_parquet(args.out / "quant_sample.parquet")
    print(f"wrote {len(markets)} markets, {len(trades)} trades to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
