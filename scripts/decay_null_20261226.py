"""Does the rank IC gate of ``deadline_decay`` pass when prices are fair by construction?

Added after the gate was seen to pass. Real bars and features are kept, and the 24-bar return
is replaced by a zero-mean draw: the price jumps to 1 with the probability that exactly pays
for the decay, and otherwise falls by it. Any IC found on that target is an artefact of ranks.
The mean test regresses the real return on the controls and the feature, without ranks.

    PYTHONPATH=. python scripts/decay_null_20261226.py --out null.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from decay_ic_20261226 import CONTROLS, NAME, event_draws, ics, load, mean_ci


def fair_returns(part: pd.DataFrame, seed: int) -> np.ndarray:
    """Zero-mean 24-bar returns. Bars of one market and day share one draw."""
    fall, up = part[NAME].to_numpy(), 1.0 - part["close"].to_numpy()
    days = part.groupby("market").cumcount() // 24
    block = part.groupby(["market", days]).ngroup().to_numpy()
    u = np.random.default_rng(seed).random(block.max() + 1)[block]
    return np.where(u < fall / (fall + up), up, -fall)


def mean_slope(part: pd.DataFrame, target: str) -> dict:
    """OLS slope of the return on the feature given the controls; -1 means no jumps at all."""
    raw = part[[*CONTROLS, NAME]].to_numpy()
    x = np.column_stack([np.ones(len(part)), raw])
    y = part[target].to_numpy()
    codes, draws = event_draws(part["event"], 1000)
    groups = [codes == c for c in range(codes.max() + 1)]
    xx = np.stack([x[g].T @ x[g] for g in groups])
    xy = np.stack([x[g].T @ y[g] for g in groups])
    boot = [np.linalg.lstsq(np.tensordot(w, xx, 1), w @ xy, rcond=None)[0][-1] for w in draws]
    slope = np.linalg.lstsq(xx.sum(0), xy.sum(0), rcond=None)[0][-1]
    return {"slope": round(float(slope), 4),
            "ci95": np.percentile(boot, [2.5, 97.5]).round(4).tolist()}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/dev"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    res = {}
    for split, part in load(a.data_dir).groupby("split"):
        part = part.reset_index(drop=True)
        fair = []
        for seed in range(5):
            part["fair"] = fair_returns(part, seed)
            fair.append(ics(part, "fair", n_boot=200))
        active = part[part[NAME] > 0.02]
        res[split] = {
            "fair_market_partial_rank_ic_by_draw": [f["partial_ic"] for f in fair],
            "fair_market_mean_return_last_draw": mean_ci(part["fair"].to_numpy(), part["event"]),
            "share_of_real_24h_returns_below_0": round(float((part["fwd24"] < 0).mean()), 4),
            "median_real_24h_return": round(float(part["fwd24"].median()), 5),
            "real_mean_slope_raw": mean_slope(part, "fwd24"),
            "real_mean_slope_mid": mean_slope(part, "mid24"),
            "real_mean_return_feature_over_2c": mean_ci(
                active["fwd24"].to_numpy(), active["event"]),
        }
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
