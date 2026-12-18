"""Generate a schema-compatible SYNTHETIC Polymarket sample for offline smoke training.

Used when huggingface.co is unreachable (e.g. sandboxed CI). Produces
``markets.parquet`` + ``quant_sample.parquet`` consumable by ``MarketLoader``.

Data-generating process (per market): latent log-odds random walk with a weak
drift toward the eventual outcome (information diffusion), observed through
noisy trades. Results trained on this data say nothing about real alpha.

Usage:
    python scripts/make_synthetic_sample.py --out data/ --n-markets 60
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _market_trades(
    rng: np.random.Generator, market_id: str, start: pd.Timestamp, n_hours: int
) -> tuple[pd.DataFrame, int]:
    outcome = int(rng.integers(0, 2))
    drift = (1.0 if outcome else -1.0) * rng.uniform(0.0, 0.03)
    steps = rng.normal(drift, rng.uniform(0.05, 0.25), n_hours)
    logit = rng.normal(0.0, 1.0) + np.cumsum(steps)
    trades_per_hour = rng.poisson(rng.uniform(2.0, 12.0), n_hours) + 1
    hour_idx = np.repeat(np.arange(n_hours), trades_per_hour)
    n = hour_idx.size
    offsets = rng.uniform(0.0, 3600.0, n)
    ts = start + pd.to_timedelta(hour_idx * 3600 + offsets, unit="s")
    noisy = logit[hour_idx] + rng.normal(0.0, 0.05, n)
    price = np.clip(1.0 / (1.0 + np.exp(-noisy)), 0.001, 0.999)
    tokens = rng.lognormal(3.0, 1.0, n)
    df = pd.DataFrame(
        {
            "market_id": market_id,
            "datetime": ts,
            "price": price,
            "usd_amount": tokens * price,
            "token_amount": tokens,
        }
    )
    return df, outcome


def build(n_markets: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2024-01-01", tz="UTC")
    metas, trades = [], []
    for i in range(n_markets):
        start = base + pd.Timedelta(hours=int(rng.integers(0, 24 * 120)))
        n_hours = int(rng.integers(120, 360))
        mid = f"synthetic-{i:04d}"
        df, outcome = _market_trades(rng, mid, start, n_hours)
        trades.append(df)
        payoff = [1.0, 0.0] if outcome else [0.0, 1.0]
        metas.append(
            {
                "market_id": mid,
                "question": f"Synthetic market {i}?",
                "end_date": start + pd.Timedelta(hours=n_hours),
                "closed": True,
                "outcome_prices": json.dumps([str(int(x)) for x in payoff]),
            }
        )
    return pd.DataFrame(metas), pd.concat(trades, ignore_index=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--n-markets", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    markets, trades = build(args.n_markets, args.seed)
    assert markets["market_id"].is_unique, "duplicate market ids"
    assert trades["price"].between(0.0, 1.0).all(), "prices out of bounds"
    markets.to_parquet(args.out / "markets.parquet", index=False)
    trades.to_parquet(args.out / "quant_sample.parquet", index=False)
    print(f"wrote {len(markets)} markets, {len(trades)} trades to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
