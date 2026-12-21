"""Generate a synthetic Polymarket-shaped sample for offline smoke training.

Used when the Hugging Face dataset is unreachable. Each market is a log-odds
random walk with a weak drift towards its eventual resolution, plus bursts of
volume that coincide with larger informational jumps. Output schema matches
``scripts/build_sample.py`` so ``MarketLoader`` consumes it unchanged.

THIS DATA IS SYNTHETIC. Metrics trained on it say nothing about real alpha.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _market_trades(rng: np.random.Generator, mid: str, start: pd.Timestamp, n_hours: int):
    yes = bool(rng.random() < 0.5)
    drift = (1.0 if yes else -1.0) * rng.uniform(0.002, 0.01)
    burst = rng.random(n_hours) < 0.08
    step = rng.normal(drift, 0.05, n_hours) + burst * rng.normal(drift * 20, 0.3, n_hours)
    logit = rng.normal(0.0, 0.5) + np.cumsum(step)
    price = 1.0 / (1.0 + np.exp(-logit))
    n_per_hour = rng.poisson(3 + 25 * burst) + 1
    hours = np.repeat(np.arange(n_hours), n_per_hour)
    offsets = rng.uniform(0, 3600, hours.size)
    ts = start + pd.to_timedelta(hours * 3600 + offsets, unit="s")
    p = np.clip(price[hours] + rng.normal(0, 0.003, hours.size), 0.001, 0.999)
    usd = rng.lognormal(3.5, 1.0, hours.size)
    trades = pd.DataFrame(
        {"market_id": mid, "datetime": ts, "price": p, "usd_amount": usd, "token_amount": usd / p}
    )
    end = start + pd.Timedelta(hours=n_hours)
    meta = {
        "market_id": mid,
        "question": f"synthetic market {mid}",
        "end_date": end,
        "closed": True,
        "outcome_prices": '["1", "0"]' if yes else '["0", "1"]',
    }
    return trades, meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-markets", type=int, default=60)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    base = pd.Timestamp("2024-01-01", tz="UTC")
    trades, metas = [], []
    for i in range(args.n_markets):
        start = base + pd.Timedelta(days=int(3 * i))  # staggered => chronological split is meaningful
        t, m = _market_trades(rng, f"syn{i:04d}", start, int(rng.integers(150, 400)))
        trades.append(t)
        metas.append(m)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metas).to_parquet(args.out / "markets.parquet", index=False)
    pd.concat(trades, ignore_index=True).to_parquet(args.out / "quant_sample.parquet", index=False)
    print(f"wrote {len(metas)} synthetic markets to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
