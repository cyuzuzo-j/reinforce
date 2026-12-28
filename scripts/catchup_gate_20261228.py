"""Validation gate of ``sibling_catchup`` on means after costs. The test split is never read.

Same target, fill filter and statistics as ``gap_gate_20261227.py``, whose helpers it uses.
It also splits the 24-bar move into close to next open, which nobody who decides at the close
can earn, and next open onwards, which an order placed after bar t can earn.

    PYTHONPATH=. python scripts/catchup_gate_20261228.py --out gate.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from gap_gate_20261227 import CONTROLS as OLD_CONTROLS
from gap_gate_20261227 import (
    HORIZONS,
    ROUND_TRIP,
    draws,
    fair_targets,
    half_spread,
    mean_ci,
)

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars
from polymarket_gym.event_book import event_columns
from polymarket_gym.features.event_sum_gap import EventSumGap
from polymarket_gym.features.sibling_catchup import SiblingCatchup
from polymarket_gym.training.splits import chronological_split

NAME = "sibling_catchup"
CONTROLS = [*OLD_CONTROLS, "event_sum_gap"]
TARGETS = ["jump", *(f"fwd{h}" for h in HORIZONS)]
BINS = [-0.51, -0.05, -0.02, -0.005, 0.005, 0.02, 0.05, 0.51]


def market_frame(job: tuple) -> pd.DataFrame:
    """Feature, controls and targets for every decision bar of one market."""
    trades, siblings, meta, split = job
    cfg, end = EnvConfig(), meta["end_date"]
    bars = build_bars(trades, cfg.bar_size, end, cfg.price_eps)
    bars = bars.join(event_columns(bars.index, cfg.bar_size, trades, siblings))
    p = bars["close"].clip(0.005, 0.995)
    logit = np.log(p / (1 - p))
    out = pd.DataFrame({"close": bars["close"], "p_var": p * (1 - p)})
    for h in (1, 8, 32, 168):  # change since listing while history is shorter than h
        out[f"r{h}"] = logit - logit.shift(h).fillna(logit.iloc[0])
    closes = bars.index + pd.Timedelta(cfg.bar_size)
    out["life_left"] = np.clip((end - closes) / (end - bars.index[0]), 0, 1)
    out["event_sum_gap"] = EventSumGap().compute(bars)
    out[NAME] = SiblingCatchup().compute(bars)
    out["others"] = bars["event_sum_others"]
    out["idle"] = bars["n_trades"] == 0
    entry = bars["open"].shift(-1)
    out["entry"], out["fillable"] = entry, bars["n_trades"].shift(-1) > 0
    out["fill_usd"] = bars["volume_usd"].shift(-1)
    out["jump"] = entry - bars["close"]
    for h in HORIZONS:
        out[f"fwd{h}"] = bars["close"].shift(-h, fill_value=meta["yes_payoff"]) - entry
    out = out.iloc[cfg.lookback - 1 : -1]
    return out.assign(split=split, market=meta["market_id"], half_spread=half_spread(trades))


def load(root: Path, splits: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Frames of all markets in ``splits`` (default: the train and validation split)."""
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    if splits is None:
        splits = dict(zip(("train", "val"), chronological_split(loader, EnvConfig(), 0.2),
                          strict=True))
    pairs = [(m, split) for split, ids in splits.items() for m in ids]
    raw = pd.read_parquet(root / "quant_sample.parquet")
    own = dict(list(raw[raw["market_id"].isin([m for m, _ in pairs])].groupby("market_id")))
    jobs = ((own[m], loader.load_siblings(m), loader.load_meta(m), s) for m, s in pairs)
    with ProcessPoolExecutor(4) as pool:
        df = pd.concat(pool.map(market_frame, jobs, chunksize=8), ignore_index=True)
    loader.close()
    return df


def slopes(part: pd.DataFrame, targets: np.ndarray) -> list[dict]:
    """Slope of each target column on the feature, given the controls."""
    x = np.column_stack([np.ones(len(part)), part[[*CONTROLS, NAME]].to_numpy()])
    codes, w = draws(part["market"], 500)
    groups = [np.flatnonzero(codes == c) for c in range(codes.max() + 1)]
    xx = np.stack([x[g].T @ x[g] for g in groups])
    xy = np.stack([x[g].T @ targets[g] for g in groups])
    boot = np.stack([np.linalg.solve(np.tensordot(k, xx, 1), np.tensordot(k, xy, 1))[-1]
                     for k in w])
    point = np.linalg.solve(xx.sum(0), xy.sum(0))[-1]
    return [{"slope": round(float(b), 4), "ci95": np.percentile(c, [2.5, 97.5]).round(4).tolist()}
            for b, c in zip(point, boot.T, strict=True)]


def edge(train: pd.DataFrame, val: pd.DataFrame, cols: list[str]) -> dict:
    """Net 24-bar return of buying YES on a linear forecast fitted on train."""
    mean, sd = train[cols].mean(), train[cols].std()
    x, v = (np.column_stack([np.ones(len(d)), (d[cols] - mean) / sd]) for d in (train, val))
    buy = v @ np.linalg.lstsq(x, train["fwd24"].to_numpy(), rcond=None)[0] > ROUND_TRIP
    return mean_ci(val["fwd24"].to_numpy()[buy] - ROUND_TRIP, val["market"][buy])


def describe(part: pd.DataFrame) -> dict:
    """Distribution of the feature, and mean moves by feature level."""
    levels = pd.cut(part[NAME], BINS)
    return {
        "n_markets": int(part["market"].nunique()), "n_bars": len(part),
        "share_exactly_0": round(float((part[NAME] == 0).mean()), 4),
        "share_bar_idle": round(float(part["idle"].mean()), 4),
        "feature_mean_sd": [round(float(v), 4) for v in (part[NAME].mean(), part[NAME].std())],
        "spearman_with_feature": part[[NAME, *CONTROLS]].corr("spearman")[NAME]
        .drop(NAME).round(3).to_dict(),
        "median_half_spread": round(float(part.groupby("market")["half_spread"].first()
                                          .median()), 5),
        "by_level": {str(k): {c: mean_ci(g[c].to_numpy(), g["market"]) for c in ("jump", "fwd24")}
                     for k, g in part.groupby(levels, observed=True)},
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/dev28"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    df = load(a.data_dir)
    df = df[df["fillable"]].reset_index(drop=True)
    parts, res = dict(list(df.groupby("split"))), {}
    for split, part in parts.items():
        res[split] = dict(zip(TARGETS, slopes(part, part[TARGETS].to_numpy()), strict=True))
        liquid = part[part["fill_usd"] >= 100]
        res[split]["fwd24_fill_bar_100_usd"] = slopes(liquid, liquid[["fwd24"]].to_numpy())[0]
        res[split]["share_of_fair_draws_with_ci_above_0"] = float(
            np.mean([f["ci95"][0] > 0 for f in slopes(part, fair_targets(part))]))
        res[split] |= describe(part)
    sets = {"controls": CONTROLS, "with_feature": [*CONTROLS, NAME], "feature_only": [NAME]}
    res["edge_val_net"] = {k: edge(parts["train"], parts["val"], v) for k, v in sets.items()}
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
