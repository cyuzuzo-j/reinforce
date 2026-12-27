"""Drift, collinearity and tail losses of ``event_sum_gap``. Run after the test was scored.

    PYTHONPATH=. python scripts/gap_risk_20261227.py --out risk.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from gap_gate_20261227 import CONTROLS, NAME, market_frame, mean_ci

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader


def frames(root: Path) -> pd.DataFrame:
    """Every bar of every traded market in a split."""
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    jobs = ((loader.load_trades(m).assign(side="BUY"), loader.load_siblings(m),
             loader.load_meta(m), root.name) for m in loader.eligible_market_ids(EnvConfig()))
    with ProcessPoolExecutor(4) as pool:
        df = pd.concat(pool.map(market_frame, jobs, chunksize=8), ignore_index=True)
    loader.close()
    return df


def closing_legs(df: pd.DataFrame) -> dict:
    """Which leg moves over the 24 bars after a fresh gap of over 2 cents?"""
    others = 1 - df["close"] - df["raw_gap"]
    ahead = df.assign(others=others).groupby("market")[["close", "others"]].shift(-24)
    use = (df[NAME] > 0.02) & ahead.notna().all(axis=1)
    return {"n": int(use.sum()), "mean_raw_gap": round(float(df["raw_gap"][use].mean()), 4),
            "mean_own_change": round(float((ahead["close"] - df["close"])[use].mean()), 4),
            "mean_siblings_change": round(float((ahead["others"] - others)[use].mean()), 4)}


def risk(root: Path) -> dict:
    df = frames(root)
    x = np.column_stack([np.ones(len(df)), df[CONTROLS]])
    y = df[NAME].to_numpy()
    fit = x @ np.linalg.lstsq(x, y, rcond=None)[0]
    markets = pd.read_parquet(root / "markets.parquet")
    paid = markets["outcome_prices"].str.replace(r"['\" ]", "", regex=True) == "[1,0]"
    fill = df[df["fillable"]]
    tail = {}
    for label, g in (("above_5c", fill[fill[NAME] > 0.05]),
                     ("within_0.5c", fill[fill[NAME].abs() < 0.005])):
        fall = g["fwd24"] < -0.2
        tail[label] = mean_ci(g["fwd24"].to_numpy(), g["market"]) | {
            "share_falls_over_20c": round(float(fall.mean()), 4),
            "share_rises_over_20c": round(float((g["fwd24"] > 0.2).mean()), 4)}
    return {
        "n_markets": int(df["market"].nunique()), "n_bars": len(df),
        "feature_mean": round(float(y.mean()), 4), "feature_sd": round(float(y.std()), 4),
        "share_exactly_0": round(float((y == 0).mean()), 4),
        "share_above_2c": round(float((y > 0.02).mean()), 4),
        "age_quartiles": df["age"].quantile([.25, .5, .75]).tolist(),
        "r2_on_controls": round(float(1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 4),
        "spearman": df[[NAME, *CONTROLS]].corr("spearman")[NAME].drop(NAME).round(3).to_dict(),
        "events_without_a_yes": round(float((~paid.groupby(markets["event_id"]).any()).mean()), 4),
        "closing_legs": closing_legs(df), "after": tail,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--splits", nargs="+", default=["dev", "test"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    res = {split: risk(Path("data") / split) for split in a.splits}
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
