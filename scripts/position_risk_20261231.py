"""Drift, collinearity and tails of ``open_position_gain`` on dev and test. Post hoc.

Run only after the test split was scored. It explains the result and decides nothing.

    PYTHONPATH=. python scripts/position_risk_20261231.py --out risk.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import position_gate_20261231 as gate

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars
from polymarket_gym.open_positions import position_columns

NAME = gate.NAME


def explained(part: pd.DataFrame, cols: list[str]) -> float:
    """Share of the feature's variance that a linear fit on ``cols`` explains."""
    x = np.column_stack([np.ones(len(part)), part[cols]])
    y = part[NAME].to_numpy()
    rest = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    return round(float(1 - rest.var() / y.var()), 3)


def open_share(root: Path, n: int = 200) -> dict:
    """How much of all traded volume is still an open position when a market stops trading.

    1 would mean that nobody ever closed, and then the feature is a VWAP gap by construction.
    """
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    shares = []
    for m in loader.eligible_market_ids(EnvConfig())[:n]:
        trades, end = loader.load_trades(m), loader.load_meta(m)["end_date"]
        bars = build_bars(trades, "1h", end)
        held = position_columns(bars.index, "1h", trades, end)["open_tokens"].iloc[-1]
        shares.append(held / (2 * bars["volume_tokens"].sum()))
    loader.close()
    return dict(zip(("p10", "median", "p90"), np.percentile(shares, [10, 50, 90]).round(3).tolist(),
                    strict=True))


def tails(part: pd.DataFrame, chosen: pd.Series) -> dict:
    """Moves over 24 bars after ``chosen`` bars, and whether the fill bar had any depth."""
    g = part[chosen]
    return gate.mean_ci(g["fwd24"].to_numpy(), g["event"]) | {
        "falls_over_20c": round(float((g["fwd24"] < -0.2).mean()), 4),
        "rises_over_20c": round(float((g["fwd24"] > 0.2).mean()), 4),
        "fill_bar_under_100_usd": round(float((g["fill_usd"] < 100).mean()), 4)}


def describe(part: pd.DataFrame) -> dict:
    """All statistics for one sample. ``fwd24`` runs from the next open."""
    others = [c for c in gate.CONTROLS if c != "vwap_gap"]
    without = gate.CONTROLS
    gate.CONTROLS = others
    alone = gate.slopes(part, part[["fwd24"]].to_numpy())[0]
    gate.CONTROLS = without
    return {
        "n_bars": len(part), "n_markets": int(part["market"].nunique()),
        "mean_sd": [round(float(v), 4) for v in (part[NAME].mean(), part[NAME].std())],
        "spearman": part[[NAME, *without]].corr("spearman")[NAME].drop(NAME).round(3).to_dict(),
        "r2_on_all_controls": explained(part, without),
        "r2_on_vwap_gap": explained(part, ["vwap_gap"]),
        "r2_without_vwap_gap": explained(part, others),
        "slope24": gate.slopes(part, part[["fwd24"]].to_numpy())[0],
        "slope24_vwap_gap_not_controlled": alone,
        "above_0.2": tails(part, part[NAME] > 0.2),
        "below_-0.2": tails(part, part[NAME] < -0.2),
        "all_bars": tails(part, part[NAME].notna()),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    roots = {"dev": Path("data/dev31"), "test": Path("data/test31")}
    res = {}
    for name, root in roots.items():
        splits = None
        if name == "test":
            loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
            splits = {"test": loader.eligible_market_ids(EnvConfig())}
            loader.close()
        df = gate.load(root, splits)
        res[name] = describe(df[df["fillable"]].reset_index(drop=True))
        res[name]["open_share_of_volume_200_markets"] = open_share(root)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
