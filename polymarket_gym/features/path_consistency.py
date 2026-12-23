"""Did the past week's move come from many small steps or from a few jumps?

    up_t  = number of upticks   in bars t-W+1 .. t
    dn_t  = number of downticks in bars t-W+1 .. t
    out_t = (up_t - dn_t) / (up_t + dn_t + prior)

Sizes are ignored on purpose: one large jump counts as a single step. Row t uses
closes at bars t-W .. t only. See ``docs/daily_plans/plan_20261223.md``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.base import FeatureTransform
from polymarket_gym.features.registry import register


@dataclass
class PathConsistency(FeatureTransform):
    """Shrunk balance of upticks and downticks over a trailing window."""

    window: int = 168
    prior: float = 10.0
    eps: float = 0.005
    min_step: float = 0.0005  # half the finest tick: smaller changes are rounding
    name: str = "path_consistency"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        """Full causal series for one market, indexed like ``history_df``."""
        # Imputation: carry the last traded price forward, as the bars already do.
        # History holds a single market, so nothing crosses between markets.
        p = history_df["close"].astype(float).ffill().clip(self.eps, 1.0 - self.eps)
        step = p.diff()
        up = (step > self.min_step).astype(float)
        down = (step < -self.min_step).astype(float)
        n_up = up.rolling(window=self.window, min_periods=1).sum()
        n_down = down.rolling(window=self.window, min_periods=1).sum()
        # Warm-up needs no fill: with no steps the ratio is 0 / prior = 0, which is
        # the intended meaning, "no evidence of direction".
        out = ((n_up - n_down) / (n_up + n_down + self.prior)).astype(np.float32)
        assert len(out) == len(history_df), f"{self.name}: length changed"
        assert not out.isna().any(), f"{self.name}: NaN in output"
        assert (out.abs() < 1.0).all(), f"{self.name}: outside (-1, 1)"
        return out

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        # Rows older than this cannot influence any row of the window.
        tail = history_df.tail(len(window_df) + self.window)
        values = self.compute(tail).reindex(window_df.index).to_numpy(dtype=np.float32)
        assert values.shape == (len(window_df),), f"{self.name}: shape mismatch"
        assert np.isfinite(values).all(), f"{self.name}: non-finite values"
        window_df[self.name] = values
        return window_df


# Register an instance and keep the class importable for tests.
register(PathConsistency())
