"""Generate a schema-compatible *synthetic* Polymarket sample for offline runs.

Use only when the real HuggingFace sample (``scripts/build_sample.py``) cannot
be downloaded. Prices follow a latent log-odds random walk with news jumps that
is softly pulled toward the (pre-drawn) resolution as expiry approaches; trade
volume rises with the absolute size of the news shock. No feature-specific
structure (e.g. volume-conditional reversal) is planted.

Usage:
    python scripts/make_synthetic_sample.py --n-markets 40 --out data/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-markets", type=int, default=40)
    p.add_argument("--hours", type=int, default=240)
    p.add_argument("--trades-per-hour", type=float, default=6.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("data"))
    return p.parse_args(argv)


def _latent_path(rng: np.random.Generator, hours: int, yes: bool) -> tuple[np.ndarray, np.ndarray]:
    """Hourly log-odds path and per-hour |shock| (drives volume)."""
    target = 4.0 if yes else -4.0
    shocks = rng.normal(0.0, 0.08, hours)
    jumps = rng.normal(0.0, 0.6, hours) * (rng.random(hours) < 0.03)
    shock = shocks + jumps
    remaining = np.arange(hours, 0, -1, dtype=float)
    pull = 1.0 / remaining  # weak early, strong near expiry
    ell = np.empty(hours)
    ell[0] = rng.normal(0.0, 1.0)
    for t in range(1, hours):  # bounded loop over a fixed horizon
        ell[t] = ell[t - 1] + 0.5 * pull[t] * (target - ell[t - 1]) + shock[t]
    return ell, np.abs(shock)


def _market_trades(
    rng: np.random.Generator, mid: str, start: pd.Timestamp, hours: int, tph: float, yes: bool
) -> pd.DataFrame:
    ell, abs_shock = _latent_path(rng, hours, yes)
    intensity = tph * (1.0 + 8.0 * abs_shock)
    counts = rng.poisson(intensity)
    hour_idx = np.repeat(np.arange(hours), counts)
    offsets = rng.uniform(0, 3600, hour_idx.size)
    ts = start + pd.to_timedelta(hour_idx * 3600 + offsets, unit="s")
    noise = rng.normal(0.0, 0.05, hour_idx.size)
    price = 1.0 / (1.0 + np.exp(-(ell[hour_idx] + noise)))
    usd = rng.lognormal(3.5, 1.0, hour_idx.size)
    return pd.DataFrame(
        {
            "datetime": ts,
            "market_id": mid,
            "price": np.clip(price, 0.001, 0.999),
            "usd_amount": usd,
            "token_amount": usd / np.clip(price, 0.001, 0.999),
        }
    ).sort_values("datetime")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    base = pd.Timestamp("2024-01-01", tz="UTC")
    metas, trades = [], []
    for i in range(args.n_markets):
        mid = f"synth-{i:03d}"
        start = base + pd.Timedelta(days=3 * i)
        yes = bool(rng.random() < 0.5)
        end = start + pd.Timedelta(hours=args.hours)
        trades.append(_market_trades(rng, mid, start, args.hours, args.trades_per_hour, yes))
        metas.append(
            {
                "market_id": mid,
                "question": f"Synthetic market {i}?",
                "end_date": end,
                "closed": True,
                "outcome_prices": '["1", "0"]' if yes else '["0", "1"]',
            }
        )
    pd.DataFrame(metas).to_parquet(args.out / "markets.parquet")
    pd.concat(trades, ignore_index=True).to_parquet(args.out / "quant_sample.parquet")
    print(f"wrote {args.n_markets} markets to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
