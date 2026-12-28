"""Drift, collinearity, tail losses and size of ``sibling_catchup``. Run after test scoring.

    PYTHONPATH=. python scripts/catchup_risk_20261228.py --out risk.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catchup_gate_20261228 import CONTROLS, NAME, load

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader

TAIL = 0.2


def frame(root: Path) -> pd.DataFrame:
    """Every decision bar of every traded market in a split."""
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    ids = loader.eligible_market_ids(EnvConfig())
    loader.close()
    return load(root, {root.name: ids})


def tail(g: pd.DataFrame) -> dict:
    """Moves after a group of decision bars, and how much money its fill bars trade."""
    return {
        "n": len(g), "n_markets": int(g["market"].nunique()),
        "mean_close_to_open": round(float(g["jump"].mean()), 4),
        "mean_fwd24": round(float(g["fwd24"].mean()), 4),
        "share_falls_over_20c": round(float((g["fwd24"] < -TAIL).mean()), 4),
        "share_rises_over_20c": round(float((g["fwd24"] > TAIL).mean()), 4),
        "median_usd_in_fill_bar": round(float(g["fill_usd"].median()), 1),
        "share_fill_bar_under_100_usd": round(float((g["fill_usd"] < 100).mean()), 4),
    }


def who_moves(df: pd.DataFrame) -> dict:
    """Last-print changes over 24 bars after |feature| > 2 cents, signed so that + is catch-up.

    Added after the test was scored, to explain the result. No choice depends on it.
    """
    now = df[["close", "others"]]
    change = df.groupby("market")[["close", "others"]].shift(-24) - now
    use = (df[NAME].abs() > 0.02) & change.notna().all(axis=1)
    sign = np.sign(df.loc[use, NAME])
    return {"n": int(use.sum()),
            "mean_size_of_sibling_move": round(float(df.loc[use, NAME].abs().mean()), 4),
            "own_price_catches_up": round(float((change.loc[use, "close"] * sign).mean()), 4),
            "siblings_move_back": round(float((change.loc[use, "others"] * sign).mean()), 4)}


def risk(root: Path) -> dict:
    df = frame(root)
    x = np.column_stack([np.ones(len(df)), df[CONTROLS]])
    y = df[NAME].to_numpy()
    fit = x @ np.linalg.lstsq(x, y, rcond=None)[0]
    fill = df[df["fillable"]]
    groups = {"above_5c": fill[fill[NAME] > 0.05], "above_2c": fill[fill[NAME] > 0.02],
              "exactly_0": fill[fill[NAME] == 0], "below_minus_5c": fill[fill[NAME] < -0.05]}
    return {
        "n_markets": int(df["market"].nunique()), "n_bars": len(df),
        "feature_mean": round(float(y.mean()), 5), "feature_sd": round(float(y.std()), 5),
        "share_exactly_0": round(float((y == 0).mean()), 4),
        "share_above_2c": round(float((y > 0.02).mean()), 4),
        "share_above_5c": round(float((y > 0.05).mean()), 4),
        "share_fillable_above_5c": round(float(df.loc[y > 0.05, "fillable"].mean()), 4),
        "share_fillable_all": round(float(df["fillable"].mean()), 4),
        "r2_on_controls": round(float(1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 4),
        "spearman": df[[NAME, *CONTROLS]].corr("spearman")[NAME].drop(NAME).round(3).to_dict(),
        "who_moves_next": who_moves(df),
        "after": {k: tail(g) for k, g in groups.items()},
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--splits", nargs="+", default=["dev28", "test28"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    res = {split: risk(Path("data") / split) for split in a.splits}
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
