"""Post hoc, dev split only: how much of a taker's edge is left at the next bar's open?

Every trade of a decision bar is marked at its own price, at the next open and 24 bars later
(payoff if trading has ended), signed by its side. Averages weight markets by bar, then resample markets.

    PYTHONPATH=. python scripts/skill_decay_20261230.py --out decay.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from informed_gate_20261230 import mean_ci

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars

GROUPS = {"skilled": 2, "placebo": 1, "unrated": 0}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/dev30"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    loader = MarketLoader(a.data_dir / "markets.parquet", a.data_dir / "quant_sample.parquet")
    trades = pd.read_parquet(a.data_dir / "quant_sample.parquet")
    parts = []
    for market, own in trades.groupby("market_id"):
        meta = loader.load_meta(market)
        bars = build_bars(own, "1h", meta["end_date"])
        t = own[own["datetime"] <= meta["end_date"]]
        i = ((t["datetime"] - bars.index[0]) // pd.Timedelta("1h")).to_numpy()
        entry = bars["open"].shift(-1).to_numpy()[i]
        later = bars["close"].shift(-24, fill_value=meta["yes_payoff"]).to_numpy()[i]
        tradable = (bars["n_trades"].shift(-1, fill_value=0) > 0).to_numpy()[i]
        sign = np.where(t["side"] == "BUY", 1.0, -1.0)
        frame = pd.DataFrame({
            "market": market, "bar": i, "taker_class": t["taker_class"].to_numpy(),
            "own_price_to_next_open": sign * (entry - t["price"].to_numpy()),
            "next_open_to_24_bars": sign * (later - entry)})
        parts.append(frame[tradable & (i >= EnvConfig().lookback - 1)])
    loader.close()
    df = pd.concat(parts)
    res = {}
    for name, kind in GROUPS.items():
        g = df[df["taker_class"] == kind].groupby(["market", "bar"], as_index=False).mean()
        res[name] = {c: mean_ci(g[c].to_numpy(), g["market"])
                     for c in ("own_price_to_next_open", "next_open_to_24_bars")}
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
