"""Rank IC of ``logit_channel_position`` on the train and validation markets.

Target: ``close_{t+24} - open_{t+1}``, the price change open to an order placed
after bar t. Intervals resample whole markets. The test split is never read.

    python scripts/channel_ic_20261222.py --out ic.json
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
from polymarket_gym.features.logit_channel import LogitChannelPosition

NAME = "logit_channel_position"
CONTROLS = ["close", "r1", "r8", "r32", "channel_32"]
OTHERS = ["rsi", "log_return_momentum", "logit_momentum_z", "range_noise_ratio"]


def market_frame(bars: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Feature, controls and targets for every bar at which the agent can act."""
    p = bars["close"].clip(0.005, 0.995)
    logit = np.log(p / (1 - p))
    out = pd.DataFrame({"close": bars["close"]})
    for h in (1, 8, 32):
        out[f"r{h}"] = logit.diff(h)
    out["channel_32"] = LogitChannelPosition(window=32).compute(bars)
    for name in (NAME, *OTHERS):
        out[name] = get(name).apply(bars.copy(), bars)[name]
    entry = bars["open"].shift(-1)
    for h in (1, 8, 24):
        out[f"fwd{h}"] = bars["close"].shift(-h) - entry
    return out.iloc[lookback - 1 :].reset_index(drop=True)


def load(root: Path) -> pd.DataFrame:
    cfg = EnvConfig()
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    splits = pd.read_parquet(root / "markets.parquet").set_index("market_id")["split"]
    frames = []
    for mid in loader.eligible_market_ids(cfg):
        end = loader.load_meta(mid)["end_date"]
        bars = build_bars(loader.load_trades(mid), cfg.bar_size, end, cfg.price_eps)
        frames.append(market_frame(bars, cfg.lookback).assign(market=mid, split=splits[mid]))
    loader.close()
    return pd.concat(frames, ignore_index=True)


def ic_from_moments(m: np.ndarray, partial: bool) -> float:
    """IC of column 0 with the last column from a moment matrix (intercept first)."""
    k = m.shape[0]
    keep = [0, *range(2, k - 1)] if partial else [0]
    pair = [1, k - 1]
    a = m[np.ix_(keep, keep)]
    b = m[np.ix_(keep, pair)]
    s = m[np.ix_(pair, pair)] - b.T @ np.linalg.solve(a, b)
    return float(s[0, 1] / np.sqrt(s[0, 0] * s[1, 1]))


def ics(df: pd.DataFrame, target: str, n_boot: int = 2000) -> dict:
    """Plain and partial rank IC with market-level bootstrap intervals."""
    d = df.dropna(subset=[target, *CONTROLS])
    ranks = d[[NAME, *CONTROLS, target]].rank().to_numpy()
    ranks = (ranks - ranks.mean(0)) / ranks.std(0)
    x = np.column_stack([np.ones(len(d)), ranks])
    codes = d["market"].astype("category").cat.codes.to_numpy()
    moments = np.stack([x[codes == c].T @ x[codes == c] for c in range(codes.max() + 1)])
    rng = np.random.default_rng(0)
    draws = rng.multinomial(len(moments), np.full(len(moments), 1 / len(moments)), n_boot)
    res = {"n_bars": len(d), "n_markets": len(moments)}
    for label, partial in (("ic", False), ("partial_ic", True)):
        boot = [ic_from_moments(np.tensordot(w, moments, 1), partial) for w in draws]
        res[label] = round(ic_from_moments(moments.sum(0), partial), 4)
        res[f"{label}_ci95"] = np.percentile(boot, [2.5, 97.5]).round(4).tolist()
    return res


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/real/dev"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    df = load(a.data_dir)
    res: dict = {}
    for split, part in df.groupby("split"):
        res[split] = {t: ics(part, t) for t in ("fwd1", "fwd8", "fwd24")}
        corr = part[[NAME, *CONTROLS, *OTHERS]].corr("spearman")[NAME].drop(NAME)
        res[split]["spearman_with_feature"] = corr.round(3).to_dict()
        edge = pd.cut(part[NAME], [-1.01, -0.9, -0.3, 0.3, 0.9, 1.01])
        by = part.groupby(edge, observed=False)["fwd24"].agg(["mean", "count"])
        res[split]["mean_fwd24_by_position"] = {
            str(k): [round(v["mean"], 5), int(v["count"])] for k, v in by.iterrows()
        }
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
