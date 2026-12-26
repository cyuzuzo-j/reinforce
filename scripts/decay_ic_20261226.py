"""Validation gate and edge check for ``deadline_decay``.

Target: value 24 bars after the decision bar minus the next open. The value is the close,
or the payoff if the market has ended by then, so settlement is included. ``mid`` targets
first move each print to the middle of the spread, which removes the bid-ask bounce.
Intervals resample whole events. The test split is never read.

    PYTHONPATH=. python scripts/decay_ic_20261226.py --out ic.json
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
from polymarket_gym.features.deadline_decay import DeadlineDecay
from polymarket_gym.spaces import _hours_to_end
from polymarket_gym.training.splits import chronological_split

NAME = "deadline_decay"
CONTROLS = ["close", "p_var", "r1", "r8", "r32", "r168", "life_left"]
HORIZONS = (1, 8, 24)
ROUND_TRIP = 0.012  # two fills at 0.5 cents plus 10 bps each, rounded up


def half_spread(trades: pd.DataFrame) -> float:
    """Half the median gap between buy and sell prints that follow within 2 minutes."""
    sign = np.where(trades["side"] == "BUY", 1.0, -1.0)
    step, flip = np.diff(trades["price"]), np.diff(sign)
    near = np.diff(trades["datetime"]) <= np.timedelta64(2, "m")
    gaps = (step * np.sign(flip))[(flip != 0) & near]
    return max(float(np.median(gaps)) / 2, 0.0) if len(gaps) else 0.0


def mid_prices(trades: pd.DataFrame, bars: pd.DataFrame, h: float) -> pd.DataFrame:
    """First and last print of every bar, moved to the middle of the spread."""
    mid = trades["price"] - h * np.where(trades["side"] == "BUY", 1.0, -1.0)
    per_bar = mid.groupby(trades["datetime"].dt.floor("1h")).agg(["first", "last"])
    per_bar = per_bar.reindex(bars.index)
    last = per_bar["last"].ffill()
    return pd.DataFrame({"open": per_bar["first"].fillna(last), "close": last})


def settled_change(prices: pd.DataFrame, h: int, payoff: float) -> pd.Series:
    """Next open to the close h bars ahead, or to the payoff once trading has ended."""
    return prices["close"].shift(-h, fill_value=payoff) - prices["open"].shift(-1)


def market_frame(job: tuple[pd.DataFrame, dict, str, str]) -> pd.DataFrame:
    """Feature, controls and targets for every bar at which the agent can act."""
    trades, meta, split, event = job
    cfg, end = EnvConfig(), meta["end_date"]
    trades = trades[trades["datetime"] <= end]
    bars = build_bars(trades, cfg.bar_size, end, cfg.price_eps)
    bars["hours_to_end"] = _hours_to_end(bars.index, end, cfg.bar_size)
    p = bars["close"].clip(0.005, 0.995)
    logit = np.log(p / (1 - p))
    out = pd.DataFrame({"close": bars["close"], "p_var": p * (1 - p)})
    for h in (1, 8, 32, 168):  # change since listing while history is shorter than h
        out[f"r{h}"] = logit - logit.shift(h).fillna(logit.iloc[0])
    total = (end - bars.index[0]) / pd.Timedelta("1h")
    out["life_left"] = bars["hours_to_end"] / total
    out["log_hours"] = np.log1p(bars["hours_to_end"])
    out[NAME] = DeadlineDecay().compute(bars)
    spread = half_spread(trades)
    mids = mid_prices(trades, bars, spread)
    for h in HORIZONS:
        out[f"fwd{h}"] = settled_change(bars, h, meta["yes_payoff"])
        out[f"mid{h}"] = settled_change(mids, h, meta["yes_payoff"])
    out["settles"] = np.arange(len(bars)) + 24 >= len(bars)
    out = out.iloc[cfg.lookback - 1 : -1].reset_index(drop=True)  # no fill after the last bar
    return out.assign(event=event, split=split, half_spread=spread, market=meta["market_id"])


def load(root: Path) -> pd.DataFrame:
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    events = pd.read_parquet(root / "markets.parquet").set_index("market_id")["event_id"]
    trades = dict(list(pd.read_parquet(root / "quant_sample.parquet").groupby("market_id")))
    splits = zip(("train", "val"), chronological_split(loader, EnvConfig(), 0.2), strict=True)
    jobs = [(trades[m], loader.load_meta(m), split, str(events[m]))
            for split, ids in splits for m in ids]
    loader.close()
    with ProcessPoolExecutor(4) as pool:
        return pd.concat(pool.map(market_frame, jobs, chunksize=8), ignore_index=True)


def event_draws(events: pd.Series, n_boot: int) -> tuple[np.ndarray, np.ndarray]:
    codes = pd.factorize(events)[0]
    n = codes.max() + 1
    return codes, np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), n_boot)


def ic_from_moments(m: np.ndarray, partial: bool) -> float:
    """IC of column 1 with the last column of a moment matrix (intercept first)."""
    k = m.shape[0]
    keep = [0, *range(2, k - 1)] if partial else [0]
    pair = [1, k - 1]
    b = m[np.ix_(keep, pair)]
    s = m[np.ix_(pair, pair)] - b.T @ np.linalg.lstsq(m[np.ix_(keep, keep)], b, rcond=None)[0]
    return float(s[0, 1] / np.sqrt(s[0, 0] * s[1, 1]))


def ics(df: pd.DataFrame, target: str, extra: tuple[str, ...] = (), n_boot: int = 2000) -> dict:
    """Plain and partial rank IC with event-level bootstrap intervals."""
    ranks = df[[NAME, *CONTROLS, *extra, target]].rank().to_numpy()
    ranks = (ranks - ranks.mean(0)) / ranks.std(0)
    x = np.column_stack([np.ones(len(df)), ranks])
    codes, draws = event_draws(df["event"], n_boot)
    moments = np.stack([x[codes == c].T @ x[codes == c] for c in range(codes.max() + 1)])
    res = {"n_bars": len(df), "n_events": len(moments)}
    for label, partial in (("ic", False), ("partial_ic", True)):
        boot = [ic_from_moments(np.tensordot(w, moments, 1), partial) for w in draws]
        res[label] = round(ic_from_moments(moments.sum(0), partial), 4)
        res[f"{label}_ci95"] = np.percentile(boot, [2.5, 97.5]).round(4).tolist()
    return res


def mean_ci(x: np.ndarray, events: pd.Series) -> dict:
    """Mean with an event-level bootstrap interval."""
    if len(x) == 0:
        return {"n": 0}
    codes, draws = event_draws(events, 2000)
    total, n = np.bincount(codes, x), np.bincount(codes)
    boot = (draws @ total) / np.maximum(draws @ n, 1)
    return {"n": len(x), "n_events": len(n), "mean": round(float(x.mean()), 5),
            "ci95": np.percentile(boot, [2.5, 97.5]).round(5).tolist()}


def edge_check(train: pd.DataFrame, val: pd.DataFrame) -> dict:
    """Net 24-bar return of trading on a linear forecast fitted on train, in price units."""
    res = {}
    for label, cols in (("controls", CONTROLS), ("with_feature", [*CONTROLS, NAME])):
        mean, sd = train[cols].mean(), train[cols].std()
        x, v = (np.column_stack([np.ones(len(d)), (d[cols] - mean) / sd]) for d in (train, val))
        beta = np.linalg.lstsq(x, train["fwd24"].to_numpy(), rcond=None)[0]
        side = np.sign(v @ beta) * (np.abs(v @ beta) > ROUND_TRIP)
        net = side * val["fwd24"].to_numpy() - ROUND_TRIP
        res[label] = {"r2_val": round(float(1 - ((val["fwd24"] - v @ beta) ** 2).sum()
                                            / ((val["fwd24"] - train["fwd24"].mean()) ** 2).sum()), 5),
                      "yes_only": mean_ci(net[side > 0], val["event"][side > 0]),
                      "yes_or_no": mean_ci(net[side != 0], val["event"][side != 0])}
    return res


def describe(part: pd.DataFrame) -> dict:
    """Collinearity, distribution, and what followed each level of the feature."""
    corr = part[[NAME, *CONTROLS, "log_hours"]].corr("spearman")[NAME].drop(NAME)
    bins = pd.cut(part[NAME], [-0.001, 0.005, 0.02, 0.05, 0.15, 1.0])
    first = part.groupby("market").first()
    return {
        "n_markets": len(first), "spearman_with_feature": corr.round(3).to_dict(),
        "feature_mean_sd": [round(float(v), 4) for v in (part[NAME].mean(), part[NAME].std())],
        "half_spread_quartiles": first["half_spread"].quantile([.25, .5, .75]).round(5).tolist(),
        "share_of_bars_settling_within_24": round(float(part["settles"].mean()), 4),
        "by_level": {str(k): mean_ci(g["fwd24"].to_numpy(), g["event"]) | {
            "mean_feature": round(float(g[NAME].mean()), 4),
            "share_up_over_0.2": round(float((g["fwd24"] > 0.2).mean()), 4),
            "share_down_over_0.2": round(float((g["fwd24"] < -0.2).mean()), 4)}
            for k, g in part.groupby(bins, observed=False)},
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/dev"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    df = load(a.data_dir)
    assert not df.isna().any(axis=None), "NaN in the analysis frame"
    parts, res = dict(list(df.groupby("split"))), {}
    for split, part in parts.items():
        res[split] = {f"{kind}{h}": ics(part, f"{kind}{h}")
                      for kind in ("fwd", "mid") for h in HORIZONS}
        res[split]["fwd24_controlling_log_hours"] = ics(part, "fwd24", ("log_hours",))
        res[split]["fwd24_without_settling_bars"] = ics(part[~part["settles"]], "fwd24")
        res[split] |= describe(part)
    res["edge_check_val"] = edge_check(parts["train"], parts["val"])
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
