"""Do parlay buyers need this market's YES or its NO?

    out_t = sum_24(combo_yes - combo_no)_t / (sum_24(combo_yes + combo_no)_t + 10)

``combo_yes`` and ``combo_no`` count the Combos first traded in a bar, see
``polymarket_gym.combo_flow``. The range is -1 to 1. Row t uses bars up to t only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.combo_flow import COMBO_COLUMNS
from polymarket_gym.features.base import FeatureTransform
from polymarket_gym.features.registry import register


@dataclass
class ComboDemand(FeatureTransform):
    """Share of recent parlays that need YES minus the share that need NO."""

    window: int = 24
    prior: float = 10.0
    name: str = "combo_demand"

    @property
    def history_bars(self) -> int:
        """Bars needed before the observation window."""
        return self.window - 1

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        """Full causal series for one market, indexed like ``history_df``."""
        # Counts have no gaps: a bar without Combos is a true 0. NaN means that the sample was
        # built without Combo data. Filling it would fake "no demand", so it is an error.
        counts = history_df[COMBO_COLUMNS].astype(float)
        if counts.isna().any(axis=None):
            raise ValueError(f"{self.name}: bars lack Combo counts; rebuild the sample")
        # min_periods=1: early rows use the bars there are, and the prior pulls them to 0.
        total = counts.rolling(self.window, min_periods=1).sum()
        out = (total["combo_yes"] - total["combo_no"]) / (total.sum(axis=1) + self.prior)
        assert len(out) == len(history_df), f"{self.name}: length changed"
        assert out.between(-1.0, 1.0).all(), f"{self.name}: outside [-1, 1]"
        return out

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        recent = history_df.tail(len(window_df) + self.history_bars)
        values = self.compute(recent).tail(len(window_df)).to_numpy(dtype=np.float32)
        assert values.shape == (len(window_df),), f"{self.name}: shape mismatch"
        assert np.isfinite(values).all(), f"{self.name}: non-finite values"
        window_df[self.name] = values
        return window_df


# Register an instance and keep the class importable for tests.
register(ComboDemand())
