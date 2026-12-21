"""Generate a synthetic Polymarket-schema sample when the HF dataset is unreachable.

Each market's YES log-odds follow a Brownian bridge from logit(p0) to a terminal
level whose sign matches the resolved outcome, plus i.i.d. trade noise. Volume is
lognormal and *independent* of price moves, so no flow-based edge is planted.

Usage:
    python scripts/make_synthetic_sample_20261125.py --out data/ --n-markets 60 --seed 0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TRADES_PER_HOUR = 6


def _market_trades(mid: str, start: pd.Timestamp, hours: int, yes: bool, rng) -> pd.DataFrame:
    n = hours * TRADES_PER_HOUR
    ts = start + pd.to_timedelta(np.sort(rng.uniform(0, hours * 3600, n)), unit="s")
    t = np.linspace(0.0, 1.0, n)
    ell0 = rng.normal(0.0, 0.8)
    ell_end = (1.0 if yes else -1.0) * rng.uniform(2.5, 5.0)
    walk = np.cumsum(rng.normal(0.0, 0.03, n))
    bridge = walk - t * walk[-1]  # pin the walk to zero at both ends
    ell = ell0 + t * (ell_end - ell0) + bridge + rng.normal(0.0, 0.05, n)
    price = 1.0 / (1.0 + np.exp(-ell))
    usd = rng.lognormal(3.5, 1.2, n)
    return pd.DataFrame(
        {
            "datetime": ts,
            "market_id": mid,
            "price": price,
            "usd_amount": usd,
            "token_amount": usd / np.clip(price, 1e-3, None),
        }
    )


def build(n_markets: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2024-01-01", tz="UTC")
    metas, trades = [], []
    for i in range(n_markets):
        mid = f"syn-{i:04d}"
        hours = int(rng.integers(120, 480))
        start = base + pd.Timedelta(hours=int(i * 36))
        yes = bool(rng.random() < 0.5)
        trades.append(_market_trades(mid, start, hours, yes, rng))
        metas.append(
            {
                "market_id": mid,
                "question": f"Synthetic market {i}?",
                "end_date": start + pd.Timedelta(hours=hours),
                "closed": True,
                "outcome_prices": '["1", "0"]' if yes else '["0", "1"]',
            }
        )
    return pd.DataFrame(metas), pd.concat(trades, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--n-markets", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    markets, trades = build(args.n_markets, args.seed)
    assert markets["market_id"].is_unique, "duplicate synthetic market ids"
    assert trades["price"].between(0.0, 1.0).all(), "synthetic price out of [0,1]"
    markets.to_parquet(args.out / "markets.parquet", index=False)
    trades.to_parquet(args.out / "quant_sample.parquet", index=False)
    print(f"wrote {len(markets)} markets, {len(trades)} trades to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
