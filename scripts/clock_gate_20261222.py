"""Offline gate for implied_resolution_clock on the chronological split.

Reports rank ICs, partial rank ICs (controls regressed out in rank space) and
95 % intervals from resampling whole markets, since bars within one overlap.

    python scripts/clock_gate_20261222.py --data-dir data_synth/null --out null.json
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
from polymarket_gym.features.implied_resolution_clock import ImpliedResolutionClock
from polymarket_gym.training.splits import chronological_split

HORIZON = 8
CONTROLS = ["uncertainty", "hl_range", "rv", "range_noise_ratio"]
STRICT = [*CONTROLS, "hl_range_mean32", "rv_mean32"]
TARGETS = ["fwd_var", "bars_left", "next_return"]


def market_frame(bars: pd.DataFrame, mid: str) -> pd.DataFrame:
    p = bars["close"]
    d2 = p.diff() ** 2
    f = pd.DataFrame({
        "market": mid,
        "clock": ImpliedResolutionClock().compute(bars),
        "clock_naive": ImpliedResolutionClock(correct_bounce=False).compute(bars),
        "uncertainty": p * (1 - p),
        "hl_range": bars["hl_range"],
        "rv": bars["rv"],
        "range_noise_ratio": get("range_noise_ratio").compute(bars),
        "hl_range_mean32": bars["hl_range"].rolling(32, min_periods=8).mean(),
        "rv_mean32": bars["rv"].rolling(32, min_periods=8).mean(),
        # Targets: every one uses bars strictly after t.
        "fwd_var": d2.rolling(HORIZON).sum().shift(-HORIZON),
        "bars_left": np.arange(len(bars))[::-1].astype(float),
        "next_return": p.shift(-1) - p,
    })
    return f.iloc[33:].dropna()


def _partial(moments: np.ndarray, idx: list[int]) -> float:
    """Partial correlation of idx[0], idx[1] given idx[2:] from [1, ranks] moments."""
    n = moments[0, 0]
    mean = moments[0, 1:] / n
    cov = moments[1:, 1:] / n - np.outer(mean, mean)
    precision = np.linalg.pinv(cov[np.ix_(idx, idx)], hermitian=True)
    return float(-precision[0, 1] / np.sqrt(precision[0, 0] * precision[1, 1]))


class RankIC:
    """Partial rank ICs with a market bootstrap (ranks are computed once)."""

    def __init__(self, f: pd.DataFrame, n_boot: int = 1000) -> None:
        self.cols = [c for c in f.columns if c != "market"]
        ranks = f[self.cols].rank(pct=True).to_numpy()
        x = np.column_stack([np.ones(len(f)), ranks])
        self.per_market = np.stack([x[i].T @ x[i] for i in f.groupby("market").indices.values()])
        m = len(self.per_market)
        counts = np.random.default_rng(0).multinomial(m, np.full(m, 1 / m), n_boot)
        self.draws = np.einsum("bm,mij->bij", counts.astype(float), self.per_market)

    def ic(self, x: str, y: str, controls: list[str]) -> float:
        idx = [self.cols.index(c) for c in (x, y, *controls)]
        return round(_partial(self.per_market.sum(axis=0), idx), 3)

    def interval(self, x: str, y: str, controls: list[str]) -> dict:
        idx = [self.cols.index(c) for c in (x, y, *controls)]
        lo, hi = np.percentile([_partial(d, idx) for d in self.draws], [2.5, 97.5])
        return {"ic": self.ic(x, y, controls), "ci95": [round(lo, 3), round(hi, 3)]}


def report(f: pd.DataFrame) -> dict:
    res = {"n_bars": len(f), "n_markets": int(f["market"].nunique())}
    r = RankIC(f)
    for x in ("clock", "clock_naive"):
        for y in TARGETS:
            res[f"{x}->{y}"] = {
                "raw": r.interval(x, y, []),
                "partial": r.interval(x, y, CONTROLS),
                "partial_strict": r.interval(x, y, STRICT),
            }
    others = [*STRICT, "clock_naive"]
    res["rho_clock_vs"] = {c: r.ic("clock", c, []) for c in others}
    res["clip_rate"] = round(float((f["clock"].abs() >= 5).mean()), 4)
    return res


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cfg = EnvConfig()
    loader = MarketLoader(a.data_dir / "markets.parquet", a.data_dir / "quant_sample.parquet")
    splits = dict(zip(("train", "eval"), chronological_split(loader, cfg, 0.2), strict=True))
    res = {}
    for name, ids in splits.items():
        frames = []
        for mid in ids:
            end = loader.load_meta(mid)["end_date"]
            frames.append(market_frame(build_bars(loader.load_trades(mid), cfg.bar_size, end), mid))
        res[name] = report(pd.concat(frames))
    loader.close()
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
