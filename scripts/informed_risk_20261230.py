"""Drift, collinearity and tail losses of ``informed_taker_flow``. Run after test scoring.

    PYTHONPATH=. python scripts/informed_risk_20261230.py --out risk.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from informed_gate_20261230 import CONTROLS, NAME, load, slopes

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader

TAIL = 0.2


def tail(g: pd.DataFrame) -> dict:
    """Moves after a group of decision bars whose next bar trades."""
    return {
        "n": len(g), "n_markets": int(g["market"].nunique()),
        "mean_fwd24": round(float(g["fwd24"].mean()), 4),
        "share_falls_over_20c": round(float((g["fwd24"] < -TAIL).mean()), 4),
        "share_rises_over_20c": round(float((g["fwd24"] > TAIL).mean()), 4),
        "median_usd_in_fill_bar": round(float(g["fill_usd"].median()), 1),
    }


def concentration(root: Path) -> dict:
    """How much volume labelled takers produce."""
    t = pd.read_parquet(root / "quant_sample.parquet",
                        columns=["market_id", "taker_class", "token_amount"])
    skilled = t["token_amount"].where(t["taker_class"] == 2, 0.0)
    share = skilled.groupby(t["market_id"]).sum() / t.groupby("market_id")["token_amount"].sum()
    return {"skilled_volume_share": round(float(skilled.sum() / t["token_amount"].sum()), 4),
            "median_market_share": round(float(share.median()), 4),
            "markets_without_any": round(float((share == 0).mean()), 4)}


def risk(root: Path) -> dict:
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    ids = loader.eligible_market_ids(EnvConfig())
    loader.close()
    df = load(root, {root.name: ids})
    x = np.column_stack([np.ones(len(df)), df[CONTROLS]])
    y = df[NAME].to_numpy()
    fit = x @ np.linalg.lstsq(x, y, rcond=None)[0]
    fill = df[df["fillable"]]
    liquid = fill[fill["fill_usd"] >= 100]
    groups = {"above_0.3": fill[fill[NAME] > 0.3], "above_0.1": fill[fill[NAME] > 0.1],
              "within_0.02": fill[fill[NAME].abs() <= 0.02], "below_-0.3": fill[fill[NAME] < -0.3]}
    return {
        "n_markets": int(df["market"].nunique()), "n_bars": len(df),
        "feature_mean": round(float(y.mean()), 5), "feature_sd": round(float(y.std()), 5),
        "share_exactly_0": round(float((y == 0).mean()), 4),
        "share_above_0.1": round(float((y > 0.1).mean()), 4),
        "share_fillable_all": round(float(df["fillable"].mean()), 4),
        "r2_on_controls": round(float(1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 4),
        "spearman": df[[NAME, *CONTROLS]].corr("spearman")[NAME].drop(NAME).round(3).to_dict(),
        "wallets": concentration(root),
        "after": {k: tail(g) for k, g in groups.items()},
        # Post hoc: the 100-dollar slope was positive on validation and negative on train.
        "slope_fwd24": slopes(fill, fill[["fwd24"]].to_numpy())[0],
        "slope_fwd24_fill_bar_100_usd": slopes(liquid, liquid[["fwd24"]].to_numpy())[0],
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--splits", nargs="+", default=["dev30", "test30"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    res = {split: risk(Path("data") / split) for split in a.splits}
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
