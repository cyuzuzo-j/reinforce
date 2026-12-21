"""Generate a schema-faithful SYNTHETIC Polymarket sample for offline training.

Used when the HuggingFace dataset is unreachable (e.g. sandboxed CI). Output
matches what ``scripts/build_sample.py`` writes, so ``scripts/train.py`` runs
unchanged. Results on this data say nothing about real-market alpha.

Each market has a latent logit random walk. Trade prints are the latent logit
plus noise whose scale is ``noise / sqrt(usd_amount / 50)`` (``--noise``; 0 =
pure martingale null control). The YES outcome is drawn from the final latent
probability.

    python scripts/synthetic_sample.py --out data/ --n-markets 30 --noise 0.15
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _market_trades(mid: str, start: pd.Timestamp, rng: np.random.Generator,
                   n_hours: int, noise: float) -> tuple[pd.DataFrame, float]:
    n = n_hours * 30  # one trade every ~2 minutes
    offsets = np.sort(rng.uniform(0, n_hours * 3600, n))
    ts = start + pd.to_timedelta(offsets, unit="s")
    latent = rng.normal(0, 1.0) + np.cumsum(rng.normal(0, 0.02, n))
    usd = rng.lognormal(mean=3.5, sigma=1.2, size=n)
    printed = latent + rng.normal(0, 1.0, n) * noise / np.sqrt(usd / 50.0)
    price = 1.0 / (1.0 + np.exp(-printed))
    p_final = 1.0 / (1.0 + np.exp(-latent[-1]))
    yes = float(rng.random() < p_final)
    trades = pd.DataFrame({
        "datetime": ts, "market_id": mid, "price": price,
        "usd_amount": usd, "token_amount": usd / np.clip(price, 0.01, 0.99),
    })
    return trades, yes


def build(n_markets: int, noise: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2024-01-01", tz="UTC")
    rows, frames = [], []
    for i in range(n_markets):
        n_hours = int(rng.integers(120, 240))
        start = base + pd.Timedelta(days=int(i * 3))
        trades, yes = _market_trades(f"syn-{i:03d}", start, rng, n_hours, noise)
        frames.append(trades)
        end = trades["datetime"].iloc[-1].ceil("1h")
        payoffs = f'["{int(yes)}", "{int(1 - yes)}"]'
        rows.append({"market_id": f"syn-{i:03d}", "question": f"Synthetic {i}?",
                     "end_date": end, "closed": True, "outcome_prices": payoffs,
                     "volume": float(trades["usd_amount"].sum())})
    markets = pd.DataFrame(rows)
    quant = pd.concat(frames, ignore_index=True)
    assert markets["market_id"].is_unique, "duplicate synthetic market ids"
    assert quant["price"].between(0.0, 1.0).all(), "price escaped [0, 1]"
    return markets, quant


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--n-markets", type=int, default=30)
    p.add_argument("--noise", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    markets, quant = build(a.n_markets, a.noise, a.seed)
    markets.to_parquet(a.out / "markets.parquet")
    quant.to_parquet(a.out / "quant_sample.parquet")
    print(f"wrote {len(markets)} markets, {len(quant)} trades to {a.out}")


if __name__ == "__main__":
    main()
