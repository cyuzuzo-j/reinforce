"""Rank IC of ``taker_size_skew`` on the train and validation markets.

Target: ``close_{t+h} - open_{t+1}``, the price change open to an order placed after
bar t. ``mid`` targets first move each print to the middle of the spread, which removes
the bid-ask bounce. Intervals resample whole events. The test split is never read.

    PYTHONPATH=. python scripts/skew_ic_20261225.py --out ic.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars
from polymarket_gym.features.taker_size_skew import TakerSizeSkew
from polymarket_gym.training.splits import chronological_split

NAME = "taker_size_skew"
CONTROLS = ["close", "r1", "r8", "r32", "r168", "tick_flow_24", "taker_imbalance_24"]
HORIZONS = (1, 8, 24)


def half_spread(trades: pd.DataFrame) -> float:
    """Half the median gap between buy and sell prints that follow within 2 minutes."""
    sign = np.where(trades["side"] == "BUY", 1.0, -1.0)
    step, flip = np.diff(trades["price"]), np.diff(sign)
    near = np.diff(trades["datetime"].astype("int64")) <= pd.Timedelta("2min").value
    gaps = (step * np.sign(flip))[(flip != 0) & near]
    return max(float(np.median(gaps)) / 2, 0.0) if len(gaps) else 0.0


def mid_prices(trades: pd.DataFrame, bars: pd.DataFrame, h: float) -> pd.DataFrame:
    """First and last print of every bar, moved to the middle of the spread."""
    mid = trades["price"] - h * np.where(trades["side"] == "BUY", 1.0, -1.0)
    per_bar = mid.groupby(trades["datetime"].dt.floor("1h")).agg(["first", "last"])
    per_bar = per_bar.reindex(bars.index)
    last = per_bar["last"].ffill()
    return pd.DataFrame({"open": per_bar["first"].fillna(last), "close": last})


def shrunk_share(net: pd.Series, volume: pd.Series) -> pd.Series:
    """The 2026-12-24 formula: 24-bar net volume over 24-bar volume plus 200 tokens."""
    return net.rolling(24, min_periods=1).sum() / (
        volume.rolling(24, min_periods=1).sum().clip(lower=0.0) + 200.0)


def market_frame(job: tuple[Path, str, str, str]) -> pd.DataFrame:
    """Feature, controls and targets for every bar at which the agent can act."""
    root, mid_id, split, event = job
    cfg = EnvConfig()
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    trades, end = loader.load_trades(mid_id), loader.load_meta(mid_id)["end_date"]
    loader.close()
    trades["datetime"] = trades["datetime"].astype("datetime64[ns, UTC]")
    bars = build_bars(trades, cfg.bar_size, end, cfg.price_eps)
    p = bars["close"].clip(0.005, 0.995)
    logit = np.log(p / (1 - p))
    out = pd.DataFrame({"close": bars["close"]})
    for h in (1, 8, 32, 168):  # change since listing while history is shorter than h
        out[f"r{h}"] = logit - logit.shift(h).fillna(logit.iloc[0])
    out[NAME] = TakerSizeSkew().compute(bars)
    guess = np.sign(bars["close"].diff().fillna(0.0)) * bars["volume_tokens"]
    out["tick_flow_24"] = shrunk_share(guess, bars["volume_tokens"])
    out["taker_imbalance_24"] = shrunk_share(bars["taker_net_tokens"], bars["volume_tokens"])
    spread = half_spread(trades)
    mids = mid_prices(trades[trades["datetime"] <= end], bars, spread)
    for h in HORIZONS:
        out[f"fwd{h}"] = bars["close"].shift(-h) - bars["open"].shift(-1)
        out[f"mid{h}"] = mids["close"].shift(-h) - mids["open"].shift(-1)
    out["traded_next"] = bars["n_trades"].shift(-1) > 0
    out = out.iloc[cfg.lookback - 1 :].reset_index(drop=True)
    return out.assign(event=event, split=split, half_spread=spread, market=mid_id)


def load(root: Path) -> pd.DataFrame:
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    events = pd.read_parquet(root / "markets.parquet").set_index("market_id")["event_id"]
    splits = zip(("train", "val"), chronological_split(loader, EnvConfig(), 0.2), strict=True)
    jobs = [(root, m, split, str(events[m])) for split, ids in splits for m in ids]
    loader.close()
    with ProcessPoolExecutor(4) as pool:
        return pd.concat(pool.map(market_frame, jobs, chunksize=8), ignore_index=True)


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


def describe(part: pd.DataFrame) -> dict:
    """Collinearity, distribution, and what followed each level of the feature."""
    corr = part[[NAME, *CONTROLS]].corr("spearman")[NAME].drop(NAME)
    by = part.groupby(pd.cut(part[NAME], [-2, -0.6, -0.2, 0.2, 0.6, 2]), observed=False)
    spreads = part.groupby("market")["half_spread"].first()
    return {
        "n_markets": int(part["market"].nunique()),
        "spearman_with_feature": corr.round(3).to_dict(),
        "feature_mean_sd": [round(float(v), 4) for v in (part[NAME].mean(), part[NAME].std())],
        "half_spread_quartiles": spreads.quantile([0.25, 0.5, 0.75]).round(5).tolist(),
        "by_level": {
            str(k): {"n": int(g["fwd24"].count()), "mean_fwd24": round(float(g["fwd24"].mean()), 5),
                     "mean_mid24": round(float(g["mid24"].mean()), 5),
                     "share_below_-0.2": round(float((g["fwd24"].dropna() < -0.2).mean()), 4)}
            for k, g in by},
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/dev"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    df = load(a.data_dir)
    res: dict = {}
    for split, part in df.groupby("split"):
        res[split] = {f"{kind}{h}": ics(part, f"{kind}{h}")
                      for kind in ("fwd", "mid") for h in HORIZONS}
        res[split]["fwd24_next_bar_traded"] = ics(part[part["traded_next"]], "fwd24")
        res[split] |= describe(part)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
