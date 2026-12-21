"""Generate a deterministic synthetic Polymarket-shaped sample for offline runs.

Used when the HuggingFace dataset is unreachable (e.g. sandboxed CI). The
output matches the schema ``MarketLoader`` expects. Prices follow a driftless
random walk in logit space that converges to the resolved outcome; trade
prices are noisy around the walk. No signal is planted for any feature, so
results on this data validate the *pipeline*, not alpha.

Usage:
    python scripts/make_synthetic_sample.py --n-markets 40 --out data/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _market_trades(rng: np.random.Generator, mid: str, start: pd.Timestamp, hours: int) -> tuple[pd.DataFrame, int]:
    yes = int(rng.random() < 0.5)
    steps = rng.normal(0.0, 0.08, hours)
    bridge = np.linspace(0.0, (4.0 if yes else -4.0), hours)  # converge to outcome
    logit_path = rng.normal(0.0, 0.5) + np.cumsum(steps) + bridge
    n_trades = rng.poisson(6, hours)
    hour_idx = np.repeat(np.arange(hours), n_trades)
    jitter = rng.normal(0.0, 0.05, hour_idx.size)
    price = 1.0 / (1.0 + np.exp(-(logit_path[hour_idx] + jitter)))
    price = np.clip(price, 0.001, 0.999)
    tokens = rng.lognormal(3.0, 1.0, hour_idx.size)
    secs = rng.uniform(0, 3600, hour_idx.size)
    ts = start + pd.to_timedelta(hour_idx * 3600 + secs, unit="s")
    df = pd.DataFrame(
        {
            "market_id": mid,
            "datetime": ts,
            "price": price,
            "usd_amount": price * tokens,
            "token_amount": tokens,
        }
    ).sort_values("datetime")
    return df, yes


def build(n_markets: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2025-01-01", tz="UTC")
    markets, trades = [], []
    for i in range(n_markets):
        mid = f"synth-{i:04d}"
        start = base + pd.Timedelta(days=int(i * 3))
        hours = int(rng.integers(150, 400))
        df, yes = _market_trades(rng, mid, start, hours)
        trades.append(df)
        markets.append(
            {
                "market_id": mid,
                "question": f"Synthetic market {i}?",
                "end_date": start + pd.Timedelta(hours=hours),
                "closed": True,
                "outcome_prices": json.dumps(["1", "0"] if yes else ["0", "1"]),
                "volume": float(df["usd_amount"].sum()),
            }
        )
    return pd.DataFrame(markets), pd.concat(trades, ignore_index=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-markets", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("data"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    markets, trades = build(args.n_markets, args.seed)
    assert markets["market_id"].is_unique, "duplicate synthetic market ids"
    assert not trades.isna().any().any(), "synthetic trades contain NaN"
    markets.to_parquet(args.out / "markets.parquet", index=False)
    trades.to_parquet(args.out / "quant_sample.parquet", index=False)
    print(f"wrote {len(markets)} markets, {len(trades)} trades to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
