"""Drift, collinearity and tail losses of ``repeat_taker_flow``. Run after test scoring.

    PYTHONPATH=. python scripts/repeat_risk_20261229.py --out risk.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_gate_20261229 import CONTROLS, NAME, load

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
    """How few wallets produce the taker volume of a market."""
    t = pd.read_parquet(root / "quant_sample.parquet",
                        columns=["market_id", "taker", "token_amount"])
    by = t.groupby(["market_id", "taker"])["token_amount"].sum()
    share = by.groupby(level=0).max() / by.groupby(level=0).sum()
    markets = t.drop_duplicates(["market_id", "taker"]).groupby("taker").size()
    busy = t["taker"].isin(markets.index[markets >= 0.1 * t["market_id"].nunique()])
    return {"median_share_of_largest_wallet": round(float(share.median()), 4),
            "volume_share_of_wallets_in_10pct_of_markets": round(
                float(t.loc[busy, "token_amount"].sum() / t["token_amount"].sum()), 4)}


def risk(root: Path) -> dict:
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    ids = loader.eligible_market_ids(EnvConfig())
    loader.close()
    df = load(root, {root.name: ids})
    x = np.column_stack([np.ones(len(df)), df[CONTROLS]])
    y = df[NAME].to_numpy()
    fit = x @ np.linalg.lstsq(x, y, rcond=None)[0]
    fill = df[df["fillable"]]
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
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--splits", nargs="+", default=["dev29", "test29"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    res = {split: risk(Path("data") / split) for split in a.splits}
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
