"""Generate a synthetic Polymarket-schema dataset for offline smoke training.

Used when the HF dataset is unreachable (e.g. sandboxed CI). Each market is a
log-odds random walk; at a random "news" time the walk acquires a drift toward
its eventual outcome, so directional information arrives mid-life — the regime
the log-odds features are designed to detect. Results on this data are a
*pipeline* check, not evidence of real-market alpha.

Usage:
    python scripts/make_synthetic_data_20261215.py --out data_synth/ --n-markets 60
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _market_trades(mid: str, start: pd.Timestamp, rng: np.random.Generator,
                   n_trades: int) -> tuple[pd.DataFrame, int]:
    l0 = rng.normal(0.0, 0.8)
    yes = int(rng.random() < 1.0 / (1.0 + np.exp(-l0)))
    news_at = int(rng.uniform(0.3, 0.8) * n_trades)
    drift = np.zeros(n_trades)
    drift[news_at:] = (1 if yes else -1) * rng.uniform(0.004, 0.012)
    logit = l0 + np.cumsum(rng.normal(0.0, 0.03, n_trades) + drift)
    price = np.round(1.0 / (1.0 + np.exp(-logit)), 3).clip(0.001, 0.999)
    gaps = rng.exponential(5.0, n_trades).cumsum()  # ~5 minutes between trades
    ts = start + pd.to_timedelta(gaps, unit="min")
    usd = rng.lognormal(3.5, 1.0, n_trades)
    df = pd.DataFrame({"datetime": ts, "market_id": mid, "price": price,
                       "usd_amount": usd, "token_amount": usd / price})
    return df, yes


def build(n_markets: int, n_trades: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2024-01-01", tz="UTC")
    trades, rows = [], []
    for i in range(n_markets):
        mid = f"synth-{i:03d}"
        start = base + pd.Timedelta(days=2 * i)  # staggered -> chronological split
        df, yes = _market_trades(mid, start, rng, n_trades)
        trades.append(df)
        rows.append({"market_id": mid, "question": f"Synthetic {i}?",
                     "end_date": df["datetime"].iloc[-1], "closed": True,
                     "outcome_prices": '["1", "0"]' if yes else '["0", "1"]'})
    return pd.DataFrame(rows), pd.concat(trades, ignore_index=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data_synth"))
    p.add_argument("--n-markets", type=int, default=60)
    p.add_argument("--n-trades", type=int, default=2400)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    markets, trades = build(a.n_markets, a.n_trades, a.seed)
    markets.to_parquet(a.out / "markets.parquet")
    trades.to_parquet(a.out / "quant_sample.parquet")
    print(f"wrote {len(markets)} markets / {len(trades)} trades to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
