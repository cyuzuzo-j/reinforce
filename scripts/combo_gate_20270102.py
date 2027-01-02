"""Gate of ``combo_demand`` on price moves before the match, after costs.

One row per decision bar whose next bar trades. The primary target is the last close at most 24
bars later, still before the match, minus the next open. Intervals resample whole matches.
Validation is scored by default. ``--split test`` is meant to run once, after all choices.

    PYTHONPATH=. python scripts/combo_gate_20270102.py --out gate.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from polymarket_gym.combo_flow import COMBO_COLUMNS, combo_columns
from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars
from polymarket_gym.features.combo_demand import ComboDemand
from polymarket_gym.training.splits import chronological_split

NAME = "combo_demand"
CONTROLS = ["close", "p_var", "r1", "r8", "r32", "life_left", "taker_imbalance"]
TARGETS = ["fwd24", "fwd1", "fwd8", "fwd_payoff"]
ROUND_TRIP = 0.012  # two fills at 0.5 cents plus 10 bps each, rounded up
BINS = [-1.01, -0.5, -0.2, -0.05, 0.05, 0.2, 0.5, 1.01]


def half_spread(trades: pd.DataFrame) -> float:
    """Half the median gap between buy and sell prints that follow within 2 minutes."""
    sign = np.where(trades["side"] == "BUY", 1.0, -1.0)
    step, flip = np.diff(trades["price"]), np.diff(sign)
    near = np.diff(trades["datetime"]) <= np.timedelta64(2, "m")
    gaps = (step * np.sign(flip))[(flip != 0) & near]
    return max(float(np.median(gaps)) / 2, 0.0) if len(gaps) else np.nan


def market_frame(job: tuple) -> pd.DataFrame:
    """Feature, controls and targets for every decision bar of one market."""
    trades, legs, meta, split = job
    cfg, end, f = EnvConfig(), meta["end_date"], ComboDemand()
    bars = build_bars(trades, cfg.bar_size, end, cfg.price_eps)
    bars = bars.join(combo_columns(legs, bars.index, cfg.bar_size))
    p = bars["close"].clip(0.005, 0.995)
    logit = np.log(p / (1 - p))
    out = pd.DataFrame({"close": bars["close"], "p_var": p * (1 - p)})
    for h in (1, 8, 32):  # change since listing while history is shorter than h
        out[f"r{h}"] = logit - logit.shift(h).fillna(logit.iloc[0])
    closes = bars.index + pd.Timedelta(cfg.bar_size)
    out["life_left"] = np.clip((end - closes) / (end - bars.index[0]), 0, 1)
    out["hours_left"] = (end - closes) / pd.Timedelta("1h")
    inside = trades[trades["datetime"] <= end]
    signed = np.where(inside["side"] == "BUY", 1.0, -1.0) * inside["token_amount"]
    net = signed.groupby(inside["datetime"].dt.floor(cfg.bar_size)).sum()
    net = net.reindex(bars.index, fill_value=0.0).rolling(24, min_periods=1).sum()
    out["taker_imbalance"] = net / (bars["volume_tokens"].rolling(24, min_periods=1).sum() + 200)
    out[NAME] = f.compute(bars)
    out["combos_24h"] = bars[COMBO_COLUMNS].sum(axis=1).rolling(24, min_periods=1).sum()
    entry = bars["open"].shift(-1)
    out["entry"], out["fillable"] = entry, bars["n_trades"].shift(-1) > 0
    out["fill_usd"] = bars["volume_usd"].shift(-1)
    for h in (1, 8, 24):
        out[f"fwd{h}"] = bars["close"].shift(-h, fill_value=bars["close"].iloc[-1]) - entry
    out["fwd_payoff"] = meta["yes_payoff"] - entry
    out = out.iloc[cfg.lookback - 1 : -1]
    return out.assign(split=split, market=meta["market_id"], match=meta["match"],
                      half_spread=half_spread(inside))


def load(root: Path, splits: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Frames of all markets in ``splits`` (default: the train and validation split)."""
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    if splits is None:
        splits = dict(zip(("train", "val"), chronological_split(loader, EnvConfig(), 0.3),
                          strict=True))
    own = dict(list(pd.read_parquet(root / "quant_sample.parquet").groupby("market_id")))
    match = pd.read_parquet(root / "markets.parquet").set_index("market_id")["match"]
    jobs = [(own[m], loader.load_combo_legs(m), loader.load_meta(m) | {"match": match[m]}, split)
            for split, ids in splits.items() for m in ids]
    loader.close()
    with ProcessPoolExecutor(4) as pool:
        df = pd.concat(pool.map(market_frame, jobs, chunksize=16), ignore_index=True)
    return df[df["fillable"]].reset_index(drop=True)


def draws(match: pd.Series, n_boot: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    codes = pd.factorize(match)[0]
    n = codes.max() + 1
    return codes, np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), n_boot)


def mean_ci(x: pd.Series, match: pd.Series) -> dict:
    """Mean of ``x`` over bars, with an interval that resamples matches."""
    if x.empty:
        return {"n": 0}
    codes, w = draws(match)
    boot = (w @ np.bincount(codes, x)) / (w @ np.bincount(codes))
    return {"n": len(x), "matches": int(codes.max() + 1), "mean": round(float(x.mean()), 5),
            "ci95": np.percentile(boot, [2.5, 97.5]).round(5).tolist()}


def slopes(part: pd.DataFrame, targets: np.ndarray, controls: list[str]) -> list[dict]:
    """Slope of each target column on the feature, given the controls."""
    x = np.column_stack([np.ones(len(part)), part[[*controls, NAME]].to_numpy()])
    codes, w = draws(part["match"])
    k = codes.max() + 1
    order = np.argsort(codes, kind="stable")
    cuts = np.searchsorted(codes[order], np.arange(k))
    xs, ys = x[order], targets[order]
    xx = np.add.reduceat(xs[:, :, None] * xs[:, None, :], cuts)
    xy = np.add.reduceat(xs[:, :, None] * ys[:, None, :], cuts)
    boot = (np.linalg.pinv(np.tensordot(w, xx, 1)) @ np.tensordot(w, xy, 1))[:, -1]
    point = (np.linalg.pinv(xx.sum(0)) @ xy.sum(0))[-1]
    return [{"slope": round(float(b), 4), "ci95": np.percentile(c, [2.5, 97.5]).round(4).tolist()}
            for b, c in zip(point, boot.T, strict=True)]


def shuffled_pass_rate(part: pd.DataFrame, n: int = 100) -> float:
    """How often the slope passes when whole matches trade their targets at random signs."""
    codes = pd.factorize(part["match"])[0]
    signs = np.random.default_rng(1).choice([-1.0, 1.0], (codes.max() + 1, n))
    y = part["fwd24"].to_numpy()[:, None] * signs[codes]
    return float(np.mean([s["ci95"][0] > 0 for s in slopes(part, y, CONTROLS)]))


def explained(part: pd.DataFrame) -> float:
    x, y = np.column_stack([np.ones(len(part)), part[CONTROLS]]), part[NAME].to_numpy()
    return round(float(1 - (y - x @ np.linalg.lstsq(x, y, rcond=None)[0]).var() / y.var()), 3)


def edge(train: pd.DataFrame, part: pd.DataFrame, cols: list[str]) -> dict:
    """Net 24-bar return of buying YES when a linear forecast fitted on train beats the costs."""
    mean, sd = train[cols].mean(), train[cols].std()
    x, v = (np.column_stack([np.ones(len(d)), (d[cols] - mean) / sd]) for d in (train, part))
    buy = v @ np.linalg.lstsq(x, train["fwd24"].to_numpy(), rcond=None)[0] > ROUND_TRIP
    return mean_ci(part["fwd24"][buy] - ROUND_TRIP, part["match"][buy])


def describe(part: pd.DataFrame) -> dict:
    """All slopes and the distribution of the feature in one split."""
    liquid, active = part[part["fill_usd"] >= 100], part[part["combos_24h"] >= 10]
    groups = part.groupby(pd.cut(part[NAME], BINS), observed=True)
    own = part.groupby("market").first()
    return {
        "bars": len(part), "markets": len(own), "matches": int(part["match"].nunique()),
        **dict(zip(TARGETS, slopes(part, part[TARGETS].to_numpy(), CONTROLS), strict=True)),
        "fwd24_without_controls": slopes(part, part[["fwd24"]].to_numpy(), [])[0],
        "fwd24_fill_bar_100_usd": slopes(liquid, liquid[["fwd24"]].to_numpy(), CONTROLS)[0],
        "fwd24_at_least_10_combos": slopes(active, active[["fwd24"]].to_numpy(), CONTROLS)[0]
        | {"bars": len(active)},
        "share_of_random_sign_draws_passing": shuffled_pass_rate(part),
        "explained_by_controls": explained(part),
        "feature_mean_sd": [round(float(v), 4) for v in (part[NAME].mean(), part[NAME].std())],
        "fwd24_sd": round(float(part["fwd24"].std()), 4),
        "share_of_bars_without_combos": round(float((part["combos_24h"] == 0).mean()), 4),
        "combos_24h_quantiles": part["combos_24h"].quantile([0.5, 0.9, 0.99]).tolist(),
        "spearman": part[[NAME, *CONTROLS]].corr("spearman")[NAME].drop(NAME).round(3).to_dict(),
        "median_half_spread": round(float(own["half_spread"].median()), 5),
        "fwd24_by_level": {str(k): mean_ci(g["fwd24"], g["match"]) for k, g in groups},
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    dev = load(a.data_dir / "dev0102")
    if a.split == "val":
        train, part = dev[dev["split"] == "train"], dev[dev["split"] == "val"]
        res = {"train": describe(train), "val": describe(part)}
    else:
        root = a.data_dir / "test0102"
        ids = pd.read_parquet(root / "markets.parquet")["market_id"].tolist()
        train, part = dev, load(root, {"test": ids})
        res = {"test": describe(part)}
    sets = {"controls": CONTROLS, "with_feature": [*CONTROLS, NAME], "feature_only": [NAME]}
    res["edge_net"] = {k: edge(train, part, v) for k, v in sets.items()}
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
