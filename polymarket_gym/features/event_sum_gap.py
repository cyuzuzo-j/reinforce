"""How cheap is this YES against the other outcomes of the same event?

    out_t = clip(1 - p_t - S_t, -0.5, 0.5) * 2^(-age_t / 24)

p_t is the close of bar t, S_t the sum of the siblings' last prices at the end of bar t, and
age_t the hours since the stalest of these prices traded. Exactly one outcome of a
``neg_risk`` event pays 1, so fair prices sum to 1. See ``docs/daily_plans/plan_20261227.md``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.base import FeatureTransform
from polymarket_gym.features.registry import register


@dataclass
class EventSumGap(FeatureTransform):
    """One minus the event's price sum, shrunk to 0 as the quotes get old."""

    half_life: float = 24.0
    cap: float = 0.5
    history_bars: int = 0  # row t needs bar t only
    name: str = "event_sum_gap"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        """Values for every row, indexed like ``history_df``."""
        age = history_df["event_age"].astype(float)
        if age.isna().any():
            raise ValueError(f"{self.name}: the data has no event information")
        assert (age >= 0.0).all(), f"{self.name}: a quote comes from the future"
        gap = 1.0 - history_df["close"].astype(float) - history_df["event_sum_others"].astype(float)
        out = gap.clip(-self.cap, self.cap) * np.exp2(-age / self.half_life)
        # Quotes are already carried forward per market in ``event_columns``. What is still
        # NaN is an event in which some outcome has never traded, so its sum is unknown. 0
        # means "no evidence of a gap", the same value that stale quotes decay to.
        out = out.fillna(0.0)
        assert len(out) == len(history_df), f"{self.name}: length changed"
        assert out.abs().le(self.cap).all(), f"{self.name}: outside the cap"
        return out

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        values = self.compute(window_df).to_numpy(dtype=np.float32)
        assert values.shape == (len(window_df),), f"{self.name}: shape mismatch"
        assert np.isfinite(values).all(), f"{self.name}: non-finite values"
        window_df[self.name] = values
        return window_df


# Register an instance and keep the class importable for tests.
register(EventSumGap())
