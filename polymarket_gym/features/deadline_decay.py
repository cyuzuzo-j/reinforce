"""How far should a "will X happen by D?" price fall in the next 24 quiet hours?

    s_t   = max(h_t - H, 0) / h_t             share of the remaining time left after H hours
    out_t = (1 - p_t)^s_t - (1 - p_t)         price now minus fair price after H quiet hours

p_t is the close of bar t and h_t the hours from that close to the scheduled deadline. If X
arrives at a constant rate, 1 - (1 - p_t)^s_t is the fair price H hours later if X has not
happened by then. See ``docs/daily_plans/plan_20261226.md``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.base import FeatureTransform
from polymarket_gym.features.registry import register


@dataclass
class DeadlineDecay(FeatureTransform):
    """Price decay due within ``horizon`` hours, in price units."""

    horizon: float = 24.0
    history_bars: int = 0  # row t needs bar t only
    name: str = "deadline_decay"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        """Values for every row, indexed like ``history_df``."""
        inputs = history_df[["close", "hours_to_end"]].astype(float)
        # Neither input can have gaps: ``build_bars`` forward-fills the close inside each
        # market, and the deadline is one constant. A NaN means the deadline is unknown.
        # Filling it with 0 would read "nothing is due", so it is an error instead.
        if inputs.isna().any(axis=None):
            raise ValueError(f"{self.name}: needs a close and a scheduled end on every bar")
        price, hours = inputs["close"], inputs["hours_to_end"]
        assert price.between(0.0, 1.0).all(), f"{self.name}: price outside [0, 1]"
        # Below ``horizon`` hours nothing is left afterwards: s = 0 and all of p is due.
        share_left = (hours - self.horizon).clip(lower=0.0) / hours.clip(lower=self.horizon)
        out = (1.0 - price) ** share_left - (1.0 - price)
        assert len(out) == len(history_df), f"{self.name}: length changed"
        assert out.between(-1e-9, 1.0).all(), f"{self.name}: outside [0, 1]"
        return out.clip(lower=0.0)

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        values = self.compute(window_df).to_numpy(dtype=np.float32)
        assert values.shape == (len(window_df),), f"{self.name}: shape mismatch"
        assert np.isfinite(values).all(), f"{self.name}: non-finite values"
        window_df[self.name] = values
        return window_df


# Register an instance and keep the class importable for tests.
register(DeadlineDecay())
