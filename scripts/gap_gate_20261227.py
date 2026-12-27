"""Validation gate of ``event_sum_gap`` on means after costs. The test split is never read.

Target: value 24 bars after the decision bar (payoff if trading has ended) minus the next
open, on bars whose next bar trades. Each event has one traded market, so intervals resample
markets.

    PYTHONPATH=. python scripts/gap_gate_20261227.py --out gate.json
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
from polymarket_gym.event_book import event_columns
from polymarket_gym.features.event_sum_gap import EventSumGap
from polymarket_gym.training.splits import chronological_split

NAME = "event_sum_gap"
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


def market_frame(job: tuple) -> pd.DataFrame:
    """Feature, controls and targets for every bar after which an order can fill."""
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
    out[NAME] = EventSumGap().compute(bars)
    out["raw_gap"] = 1 - bars["close"] - bars["event_sum_others"]
    out["age"] = bars["event_age"]
    entry = bars["open"].shift(-1)
    for h in HORIZONS:
        out[f"fwd{h}"] = bars["close"].shift(-h, fill_value=meta["yes_payoff"]) - entry
    out["entry"], out["fillable"] = entry, bars["n_trades"].shift(-1) > 0
    out = out.iloc[cfg.lookback - 1 : -1]
    return out.assign(split=split, market=meta["market_id"], half_spread=half_spread(trades))


def load(root: Path) -> pd.DataFrame:
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    raw = pd.read_parquet(root / "quant_sample.parquet", columns=["market_id", "side", "price",
                                                                  "datetime", "usd_amount",
                                                                  "token_amount"])
    splits = zip(("train", "val"), chronological_split(loader, EnvConfig(), 0.2), strict=True)
    pairs = [(m, split) for split, ids in splits for m in ids]
    own = dict(list(raw[raw["market_id"].isin([m for m, _ in pairs])].groupby("market_id")))
    jobs = ((own[m], loader.load_siblings(m), loader.load_meta(m), s) for m, s in pairs)
    with ProcessPoolExecutor(4) as pool:
        df = pd.concat(pool.map(market_frame, jobs, chunksize=8), ignore_index=True)
    loader.close()
    return df


def draws(market: pd.Series, n_boot: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    codes = pd.factorize(market)[0]
    n = codes.max() + 1
    return codes, np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), n_boot)


def mean_ci(x: np.ndarray, market: pd.Series) -> dict:
    if len(x) == 0:
        return {"n": 0}
    codes, w = draws(market)
    total, n = np.bincount(codes, x), np.bincount(codes)
    boot = (w @ total) / (w @ n)
    return {"n": len(x), "n_markets": len(n), "mean": round(float(x.mean()), 5),
            "ci95": np.percentile(boot, [2.5, 97.5]).round(5).tolist()}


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


def fair_targets(part: pd.DataFrame, n: int = 200) -> np.ndarray:
    """Payoffs drawn at the first entry price, shared by all bars of a market, minus their mean."""
    codes = pd.factorize(part["market"])[0]
    first = part.groupby("market", sort=False)["entry"].first().to_numpy()
    wins = np.random.default_rng(1).random((len(first), n)) < first[:, None]
    return (wins - first[:, None])[codes]


def edge(train: pd.DataFrame, val: pd.DataFrame, cols: list[str]) -> dict:
    """Net 24-bar return of buying YES on a linear forecast fitted on train."""
    mean, sd = train[cols].mean(), train[cols].std()
    x, v = (np.column_stack([np.ones(len(d)), (d[cols] - mean) / sd]) for d in (train, val))
    forecast = v @ np.linalg.lstsq(x, train["fwd24"].to_numpy(), rcond=None)[0]
    buy = forecast > ROUND_TRIP
    return mean_ci(val["fwd24"].to_numpy()[buy] - ROUND_TRIP, val["market"][buy])


def describe(part: pd.DataFrame) -> dict:
    bins = pd.cut(part[NAME], [-0.51, -0.05, -0.02, -0.005, 0.005, 0.02, 0.05, 0.51])
    first = part.groupby("market").first()
    return {
        "n_markets": len(first), "n_bars": len(part),
        "spearman_with_feature": part[[NAME, *CONTROLS]].corr("spearman")[NAME]
        .drop(NAME).round(3).to_dict(),
        "feature_mean_sd": [round(float(v), 4) for v in (part[NAME].mean(), part[NAME].std())],
        "raw_gap_quantiles_5_25_50_75_95":
            part["raw_gap"].quantile([.05, .25, .5, .75, .95]).round(4).tolist(),
        "share_sum_unknown": round(float(part["raw_gap"].isna().mean()), 4),
        "age_quartiles": part["age"].quantile([.25, .5, .75]).tolist(),
        "median_half_spread": round(float(first["half_spread"].median()), 5),
        "by_level": {str(k): mean_ci(g["fwd24"].to_numpy(), g["market"])
                     for k, g in part.groupby(bins, observed=True)},
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/dev"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    df = load(a.data_dir)
    df = df[df["fillable"]].reset_index(drop=True)
    parts, res = dict(list(df.groupby("split"))), {}
    names = [f"fwd{h}" for h in HORIZONS]
    for split, part in parts.items():
        res[split] = dict(zip(names, slopes(part, part[names].to_numpy()), strict=True))
        fresh = part[part["age"] <= 2]
        res[split]["fwd24_quotes_at_most_2h_old"] = slopes(fresh, fresh[["fwd24"]].to_numpy())[0]
        fair = slopes(part, fair_targets(part))
        res[split]["share_of_fair_draws_with_ci_above_0"] = float(
            np.mean([f["ci95"][0] > 0 for f in fair]))
        res[split] |= describe(part)
    res["edge_val_net"] = {"controls": edge(parts["train"], parts["val"], CONTROLS),
                           "with_feature": edge(parts["train"], parts["val"], [*CONTROLS, NAME]),
                           "feature_only": edge(parts["train"], parts["val"], [NAME])}
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
