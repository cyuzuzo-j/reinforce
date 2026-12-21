"""Build a synthetic Polymarket-schema sample when the HF dataset is unreachable.

Produces ``<out>/markets.parquet`` and ``<out>/quant_sample.parquet`` in exactly
the schema ``MarketLoader`` reads. Each market has a hidden binary outcome;
trade flow mixes noise traders with sporadic bursts of informed traders who
push log-odds toward the outcome with larger size. This is a *pipeline* test
bed, not evidence of real-market alpha.

Usage:
    python scripts/build_synthetic_20261211.py --n-markets 40 --out data/ --seed 0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-markets", type=int, default=40)
    p.add_argument("--hours", type=int, default=144, help="market lifetime in hours")
    p.add_argument("--trade-prob", type=float, default=0.35, help="P(trade) per minute")
    p.add_argument("--informed-frac", type=float, default=0.2, help="share of informed hours")
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def _market_trades(
    rng: np.random.Generator, market_id: str, start: pd.Timestamp, outcome: int, args
) -> pd.DataFrame:
    n_min = args.hours * 60
    informed_hour = rng.random(args.hours) < args.informed_frac
    informed = np.repeat(informed_hour, 60)
    direction = 1.0 if outcome == 1 else -1.0
    noise = rng.normal(0.0, 0.01, n_min)
    push = np.where(informed, direction * rng.uniform(0.001, 0.0036, n_min), 0.0)
    logit0 = rng.normal(0.0, 0.8)
    logit = logit0 + np.cumsum(noise + push)
    price = np.clip(1.0 / (1.0 + np.exp(-logit)), 0.01, 0.99)
    usd = np.where(informed, rng.lognormal(5.0, 0.5, n_min), rng.lognormal(3.0, 1.0, n_min))
    traded = rng.random(n_min) < args.trade_prob
    ts = pd.date_range(start, periods=n_min, freq="1min", tz="UTC")
    df = pd.DataFrame(
        {
            "datetime": ts,
            "market_id": market_id,
            "price": price,
            "usd_amount": usd,
            "token_amount": usd / price,
        }
    )
    return df.loc[traded].reset_index(drop=True)


def build(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(args.seed)
    base = pd.Timestamp("2024-01-01", tz="UTC")
    markets, trades = [], []
    for i in range(args.n_markets):
        mid = f"syn-{i:04d}"
        start = base + pd.Timedelta(days=7 * i)
        outcome = int(rng.random() < 0.5)
        tdf = _market_trades(rng, mid, start, outcome, args)
        trades.append(tdf)
        markets.append(
            {
                "market_id": mid,
                "question": f"Synthetic market {i}?",
                "end_date": tdf["datetime"].iloc[-1],
                "closed": True,
                "outcome_prices": '["1", "0"]' if outcome else '["0", "1"]',
            }
        )
    mdf = pd.DataFrame(markets)
    qdf = pd.concat(trades, ignore_index=True)
    assert mdf["market_id"].is_unique, "duplicate market ids"
    assert qdf["datetime"].is_monotonic_increasing, "trades must be chronological"
    return mdf, qdf


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    mdf, qdf = build(args)
    mdf.to_parquet(args.out / "markets.parquet", index=False)
    qdf.to_parquet(args.out / "quant_sample.parquet", index=False)
    print(f"wrote {len(mdf)} markets, {len(qdf)} trades to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
