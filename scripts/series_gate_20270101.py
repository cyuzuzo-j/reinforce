"""Gate of ``series_bias`` on the payoff after costs: one row per market of the pool.

Entry is the open of the first traded bar after the 32nd. Validation is scored by default.
``--split test`` scores the test pool and is meant to run once, after all choices are final.

    PYTHONPATH=. python scripts/series_gate_20270101.py --out gate.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from polymarket_gym.config import EnvConfig
from polymarket_gym.features.series_bias import SeriesBias

NAME = "series_bias"
CONTROLS = ["p", "p_var", "r32", "life_left", "taker_imbalance"]
VAL_FROM = pd.Timestamp("2026-08-01", tz="UTC")
ROUND_TRIP = 0.012  # two fills at 0.5 cents plus 10 bps each, rounded up
BINS = [-0.26, -0.03, -0.01, -0.003, 0.003, 0.01, 0.03, 0.26]


def frame(path: Path) -> pd.DataFrame:
    """Feature, controls and targets at the entry of every market."""
    df, cfg = pd.read_parquet(path), EnvConfig()
    df = df.rename(columns={"p": "close"})
    for col in ("close", "p0", "entry", "last24"):
        df[col] = df[col].clip(cfg.price_eps, 1 - cfg.price_eps)
    df[NAME] = SeriesBias().compute(df)
    df = df.rename(columns={"close": "p"})
    q, q0 = df["p"].clip(0.005, 0.995), df["p0"].clip(0.005, 0.995)
    df["p_var"] = df["p"] * (1 - df["p"])
    df["r32"] = np.log(q / (1 - q)) - np.log(q0 / (1 - q0))
    span = df["end_date"] - df["first"]
    df["life_left"] = ((df["end_date"] - df["entry_hour"]) / span).clip(0, 1)
    df["taker_imbalance"] = df["net"] / (df["tokens"] + 200)
    # 24 bars after entry, or the payoff if trading has ended by then.
    ended = df["last_hour"] < df["entry_hour"] + pd.Timedelta("24h")
    df["fwd24"] = df["last24"].where(~ended, df["payoff"]) - df["entry"]
    df["fwd_payoff"] = df["payoff"] - df["entry"]
    assert df[[NAME, *CONTROLS, "fwd24", "fwd_payoff"]].notna().all().all(), "missing value"
    return df


def draws(cluster: pd.Series, n_boot: int) -> tuple[np.ndarray, np.ndarray]:
    codes = pd.factorize(cluster)[0]
    n = codes.max() + 1
    return codes, np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), n_boot)


def ci(x: np.ndarray) -> list[float]:
    return np.percentile(x, [2.5, 97.5]).round(4).tolist()


def mean_ci(x: pd.Series, part: pd.DataFrame) -> dict:
    """Mean with intervals that resample events, and whole series."""
    if x.empty:
        return {"n": 0}
    out = {"n": len(x), "mean": round(float(x.mean()), 4)}
    for name, col in (("ci95_events", "event_id"), ("ci95_series", "series")):
        codes, w = draws(part.loc[x.index, col], 2000)
        out[name] = ci((w @ np.bincount(codes, x)) / (w @ np.bincount(codes)))
    return out


def slopes(part: pd.DataFrame, y: np.ndarray, cols: list[str], cluster: str) -> tuple:
    """Slope of each column of ``y`` on the last of ``cols``, and its bootstrap draws."""
    x = np.column_stack([np.ones(len(part)), part[cols].to_numpy()])
    codes, w = draws(part[cluster], 1000)
    k = codes.max() + 1
    xx, xy = np.zeros((k, x.shape[1], x.shape[1])), np.zeros((k, x.shape[1], y.shape[1]))
    np.add.at(xx, codes, x[:, :, None] * x[:, None, :])
    np.add.at(xy, codes, x[:, :, None] * y[:, None, :])
    boot = np.linalg.pinv(np.tensordot(w, xx, 1)) @ np.tensordot(w, xy, 1)
    return (np.linalg.pinv(xx.sum(0)) @ xy.sum(0))[-1], boot[:, -1]


def slope(part: pd.DataFrame, target: str, cols: list[str]) -> dict:
    out = {"n": len(part)}
    for name, cluster in (("ci95_events", "event_id"), ("ci95_series", "series")):
        point, boot = slopes(part, part[[target]].to_numpy(), cols, cluster)
        out["slope"] = round(float(point[0]), 3)
        out[name] = ci(boot[:, 0])
    return out


def fair_pass_rate(part: pd.DataFrame, n: int = 200) -> dict:
    """How often payoffs drawn at the entry price would pass the slope test, by cluster."""
    rng = np.random.default_rng(1)
    entry = part["entry"].to_numpy()[:, None]
    y = (rng.random((len(part), n)) < entry) - entry
    return {c: float(np.mean(np.percentile(slopes(part, y, [*CONTROLS, NAME], c)[1], 2.5, axis=0)
                             > 0)) for c in ("event_id", "series")}


def explained(part: pd.DataFrame) -> float:
    x, y = np.column_stack([np.ones(len(part)), part[CONTROLS]]), part[NAME].to_numpy()
    return round(float(1 - (y - x @ np.linalg.lstsq(x, y, rcond=None)[0]).var() / y.var()), 3)


def edge(train: pd.DataFrame, part: pd.DataFrame, cols: list[str]) -> dict:
    """Net payoff of buying YES when a linear forecast fitted on train exceeds the costs."""
    mean, sd = train[cols].mean(), train[cols].std()
    x, v = (np.column_stack([np.ones(len(d)), (d[cols] - mean) / sd]) for d in (train, part))
    buy = v @ np.linalg.lstsq(x, train["fwd_payoff"].to_numpy(), rcond=None)[0] > ROUND_TRIP
    return mean_ci(part["fwd_payoff"][buy] - ROUND_TRIP, part)


def describe(part: pd.DataFrame) -> dict:
    """All slopes and the distribution of the feature in one sample."""
    full, known = [*CONTROLS, NAME], part[part["n_prior_events"] > 0]
    top = part["series"].value_counts().index[0]
    groups = part.groupby(pd.cut(part[NAME], BINS), observed=True)
    return {
        "markets": len(part), "events": int(part["event_id"].nunique()),
        "series": int(part["series"].nunique()),
        "payoff": slope(part, "fwd_payoff", full),
        "payoff_without_controls": slope(part, "fwd_payoff", [NAME]),
        "payoff_fill_bar_100_usd": slope(part[part["entry_usd"] >= 100], "fwd_payoff", full),
        "payoff_only_with_history": slope(known, "fwd_payoff", full),
        "payoff_without_largest_series": slope(part[part["series"] != top], "fwd_payoff", full),
        "24_bars": slope(part, "fwd24", full),
        "fair_draws_passing": fair_pass_rate(part),
        "explained_by_controls": explained(part),
        "mean_sd": [round(float(v), 4) for v in (part[NAME].mean(), part[NAME].std())],
        "share_zero": round(float((part[NAME] == 0).mean()), 3),
        "spearman": part[[NAME, *CONTROLS]].corr("spearman")[NAME].drop(NAME).round(3).to_dict(),
        "mean_payoff_gain": mean_ci(part["fwd_payoff"], part),
        "by_level": {str(k): mean_ci(g["fwd_payoff"], part) for k, g in groups},
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    dev = frame(a.data_dir / "dev0101/pool.parquet")
    if a.split == "val":
        train, part = dev[dev["end_date"] < VAL_FROM], dev[dev["created_at"] >= VAL_FROM]
        res = {"train": describe(train), "val": describe(part)}
    else:
        train, part = dev, frame(a.data_dir / "test0101/pool.parquet")
        res = {"test": describe(part)}
    sets = {"controls": CONTROLS, "with_feature": [*CONTROLS, NAME], "feature_only": [NAME]}
    res["edge_net"] = {k: edge(train, part, v) for k, v in sets.items()}
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
