"""Synthetic markets whose price is an exact martingale in probability.

A latent Brownian motion z runs on a clock that ends at 1; the outcome is
sign(z_1) and the fair price is Phi(z_s / sqrt(1 - s)). Trading stops at
s = 0.97 and the outcome is drawn from the last fair price. Trading intensity
varies by market (persistent log-volatility), and prints carry independent noise
that mimics bid-ask bounce.

KNOWN LIMIT: the *fair* price is a martingale, but the *printed* price is not a
fair game below about 0.05. The noise is additive, so a buyer who spends a fixed
amount of cash gains from E[1/print] > 1/fair: about +62 % per buy at p = 0.01.
Use this data for offline diagnostics, not as a zero-edge RL environment.

    python scripts/make_martingale_sample_20261222.py --out data_synth/null
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

_TRADED_CLOCK = 0.97
_LAMBDA = 0.97


def _clock(rng: np.random.Generator, hours: int) -> np.ndarray:
    """Cumulative share of information released by each hour, ending at 0.97."""
    shocks = rng.normal(0.0, 0.25, hours)
    kernel = _LAMBDA ** np.arange(hours)
    log_vol = np.convolve(shocks, kernel)[:hours]
    rate = np.exp(log_vol)
    return _TRADED_CLOCK * np.cumsum(rate) / rate.sum()


def _market(rng: np.random.Generator, mid: str, start: pd.Timestamp, hours: int, noise: float):
    s = _clock(rng, hours)
    z = np.cumsum(rng.normal(0.0, 1.0, hours) * np.sqrt(np.diff(s, prepend=0.0)))
    fair = ndtr((z + rng.normal(0.0, 0.5)) / np.sqrt(1.0 - s))
    hour = np.repeat(np.arange(hours), rng.poisson(6, hours))
    price = np.clip(fair[hour] + rng.normal(0.0, noise, hour.size), 0.001, 0.999)
    tokens = rng.lognormal(3.0, 1.0, hour.size)
    offset = np.sort(hour * 3600.0 + rng.uniform(0, 3600, hour.size))
    trades = pd.DataFrame({
        "market_id": mid,
        "datetime": start + pd.to_timedelta(offset, unit="s"),
        "price": price,
        "usd_amount": price * tokens,
        "token_amount": tokens,
    })
    return trades, int(rng.random() < fair[-1])


def build(n_markets: int, seed: int, noise: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2025-01-01", tz="UTC")
    rows, frames = [], []
    for i in range(n_markets):
        hours = int(rng.integers(150, 400))
        start = base + pd.Timedelta(days=3 * i)
        trades, yes = _market(rng, f"mart-{i:04d}", start, hours, noise)
        frames.append(trades)
        rows.append({
            "market_id": f"mart-{i:04d}",
            "question": f"Synthetic martingale {i}?",
            "end_date": start + pd.Timedelta(hours=hours),
            "closed": True,
            "outcome_prices": json.dumps(["1", "0"] if yes else ["0", "1"]),
            "volume": float(trades["usd_amount"].sum()),
        })
    return pd.DataFrame(rows), pd.concat(frames, ignore_index=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-markets", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise", type=float, default=0.005)
    p.add_argument("--out", type=Path, default=Path("data_synth/null"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    markets, trades = build(args.n_markets, args.seed, args.noise)
    assert markets["market_id"].is_unique, "duplicate market ids"
    assert trades["price"].between(0.0, 1.0).all(), "price escaped [0, 1]"
    markets.to_parquet(args.out / "markets.parquet", index=False)
    trades.to_parquet(args.out / "quant_sample.parquet", index=False)
    print(f"wrote {len(markets)} markets, {len(trades)} trades to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
