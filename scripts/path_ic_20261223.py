"""Rank IC of ``path_consistency`` on the train and validation markets.

Target: ``close_{t+h} - open_{t+1}``, the price change open to an order placed after
bar t. Intervals resample whole events. The test split is never read.

    PYTHONPATH=. python scripts/path_ic_20261223.py --out ic.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars
from polymarket_gym.features import get
from polymarket_gym.features.path_consistency import PathConsistency
from polymarket_gym.training.splits import chronological_split

NAME = "path_consistency"
CONTROLS = ["close", "r1", "r8", "r32", "r168", "path_32"]
OTHERS = ["rsi", "logit_momentum_z", "logit_efficiency_ratio", "signed_flow_imbalance"]
HORIZONS = (1, 8, 24)


def market_frame(bars: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Feature, controls and targets for every bar at which the agent can act."""
    p = bars["close"].clip(0.005, 0.995)
    logit = np.log(p / (1 - p))
    out = pd.DataFrame({"close": bars["close"]})
    for h in (1, 8, 32, 168):  # change since listing while history is shorter than h
        out[f"r{h}"] = logit - logit.shift(h).fillna(logit.iloc[0])
    out["path_32"] = PathConsistency(window=32).compute(bars)
    for name in (NAME, *OTHERS):
        out[name] = get(name).apply(bars.copy(), bars)[name]
    entry = bars["open"].shift(-1)
    for h in HORIZONS:
        out[f"fwd{h}"] = bars["close"].shift(-h) - entry
    out["traded_next"] = bars["n_trades"].shift(-1) > 0
    out["full_window"] = np.arange(len(bars)) >= 168
    return out.iloc[lookback - 1 :].reset_index(drop=True)


def load(root: Path) -> pd.DataFrame:
    cfg = EnvConfig()
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    events = pd.read_parquet(root / "markets.parquet").set_index("market_id")["event_id"]
    frames = []
    splits = zip(("train", "val"), chronological_split(loader, cfg, 0.2), strict=True)
    for split, ids in splits:
        for mid in ids:
            end = loader.load_meta(mid)["end_date"]
            bars = build_bars(loader.load_trades(mid), cfg.bar_size, end, cfg.price_eps)
            frame = market_frame(bars, cfg.lookback)
            frames.append(frame.assign(event=str(events[mid]), split=split))
    loader.close()
    return pd.concat(frames, ignore_index=True)


def ic_from_moments(m: np.ndarray, partial: bool) -> float:
    """IC of column 1 with the last column of a moment matrix (intercept first)."""
    k = m.shape[0]
    keep = [0, *range(2, k - 1)] if partial else [0]
    pair = [1, k - 1]
    b = m[np.ix_(keep, pair)]
    s = m[np.ix_(pair, pair)] - b.T @ np.linalg.lstsq(m[np.ix_(keep, keep)], b, rcond=None)[0]
    return float(s[0, 1] / np.sqrt(s[0, 0] * s[1, 1]))


def ics(df: pd.DataFrame, target: str, n_boot: int = 2000) -> dict:
    """Plain and partial rank IC with event-level bootstrap intervals."""
    d = df.dropna(subset=[target])
    ranks = d[[NAME, *CONTROLS, target]].rank().to_numpy()
    ranks = (ranks - ranks.mean(0)) / ranks.std(0)
    x = np.column_stack([np.ones(len(d)), ranks])
    codes = d["event"].astype("category").cat.codes.to_numpy()
    moments = np.stack([x[codes == c].T @ x[codes == c] for c in range(codes.max() + 1)])
    draws = np.random.default_rng(0).multinomial(
        len(moments), np.full(len(moments), 1 / len(moments)), n_boot)
    res = {"n_bars": len(d), "n_events": len(moments)}
    for label, partial in (("ic", False), ("partial_ic", True)):
        boot = [ic_from_moments(np.tensordot(w, moments, 1), partial) for w in draws]
        res[label] = round(ic_from_moments(moments.sum(0), partial), 4)
        res[f"{label}_ci95"] = np.percentile(boot, [2.5, 97.5]).round(4).tolist()
    return res


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/dev"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    df = load(a.data_dir)
    res: dict = {}
    for split, part in df.groupby("split"):
        res[split] = {f"fwd{h}": ics(part, f"fwd{h}") for h in HORIZONS}
        res[split]["fwd24_next_bar_traded"] = ics(part[part["traded_next"]], "fwd24")
        res[split]["fwd24_full_window"] = ics(part[part["full_window"]], "fwd24")
        corr = part[[NAME, *CONTROLS, *OTHERS]].corr("spearman")[NAME].drop(NAME)
        res[split]["spearman_with_feature"] = corr.round(3).to_dict()
        res[split]["share_full_window"] = round(float(part["full_window"].mean()), 3)
        res[split]["feature_mean_sd"] = [round(float(v), 4) for v in
                                         (part[NAME].mean(), part[NAME].std())]
        by = part.groupby(pd.cut(part[NAME], [-1, -0.3, -0.1, 0.1, 0.3, 1]), observed=False)
        res[split]["fwd24_by_level"] = {
            str(k): {"n": int(g["fwd24"].count()), "mean": round(float(g["fwd24"].mean()), 5),
                     "share_below_-0.2": round(float((g["fwd24"].dropna() < -0.2).mean()), 4)}
            for k, g in by}
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
