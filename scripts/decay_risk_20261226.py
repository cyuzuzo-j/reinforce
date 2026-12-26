"""Collinearity, drift from dev to test, and how often ``end_date`` misses the deadline.

Run after the test split has been scored. Nothing here feeds back into the feature.

    PYTHONPATH=. python scripts/decay_risk_20261226.py --out risk.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from decay_ic_20261226 import CONTROLS, NAME, market_frame, mean_ci

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader


def frames(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    markets = pd.read_parquet(root / "markets.parquet").set_index("market_id")
    trades = pd.read_parquet(root / "quant_sample.parquet").groupby("market_id")
    jobs = [(t, loader.load_meta(m), root.name, str(markets.loc[m, "event_id"]))
            for m, t in trades if m in set(loader.eligible_market_ids(EnvConfig()))]
    loader.close()
    with ProcessPoolExecutor(4) as pool:
        return pd.concat(pool.map(market_frame, jobs, chunksize=8), ignore_index=True), markets


def summarise(d: pd.DataFrame, markets: pd.DataFrame) -> dict:
    x = np.column_stack([np.ones(len(d)), d[CONTROLS].to_numpy()])
    y = d[NAME].to_numpy()
    resid = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    miss = (markets["dataset_end_date"] - markets["end_date"]) / pd.Timedelta("1D")
    yes = markets["outcome_prices"].str.replace(r"[^01]", "", regex=True) == "10"
    high = d[d[NAME] > 0.05]
    return {
        "n_bars": len(d), "n_markets": len(markets), "n_events": int(d["event"].nunique()),
        "feature_mean_sd": [round(float(y.mean()), 4), round(float(y.std()), 4)],
        "r2_of_feature_on_controls": round(float(1 - resid.var() / y.var()), 4),
        "share_resolved_yes": round(float(yes.mean()), 4),
        "share_end_date_over_1d_early": {
            "yes": round(float((miss[yes] < -1).mean()), 4),
            "no": round(float((miss[~yes] < -1).mean()), 4)},
        "return_24h_all_bars": mean_ci(d["fwd24"].to_numpy(), d["event"]),
        "return_24h_feature_over_5c": mean_ci(high["fwd24"].to_numpy(), high["event"]),
        "share_down_over_20c_feature_over_5c": round(float((high["fwd24"] < -0.2).mean()), 4),
        "share_up_over_20c_feature_over_5c": round(float((high["fwd24"] > 0.2).mean()), 4),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    res = {name: summarise(*frames(Path("data") / name)) for name in ("dev", "test")}
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
