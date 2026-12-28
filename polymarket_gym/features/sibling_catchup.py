"""Have the other outcomes of the event moved since this market last traded?

    out_t = clip(-(S_t - S_at_own_last_trade), -0.5, 0.5)

S is the sum of the siblings' last prices, read at the end of bar t and just before this
market's own last trade. Exactly one outcome of a ``neg_risk`` event pays 1, so a fall of
the siblings should lift this market. See ``docs/daily_plans/plan_20261228.md``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.base import FeatureTransform
from polymarket_gym.features.registry import register


@dataclass
class SiblingCatchup(FeatureTransform):
    """Minus the siblings' price change since the market's own last trade."""

    cap: float = 0.5
    history_bars: int = 0  # row t needs bar t only
    name: str = "sibling_catchup"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        """Values for every row, indexed like ``history_df``."""
        move = history_df["event_move"].astype(float)
        # No NaN handling is needed beyond this check: ``event_columns`` carries quotes
        # forward per market and uses 0 for a sibling whose change is unknown. 0 means "no
        # news since our last trade", so it is the right neutral value. NaN can only mean
        # that the data has no event information, and hiding that would fake a feature.
        if move.isna().any():
            raise ValueError(f"{self.name}: the data has no event information")
        out = (0.0 - move).clip(-self.cap, self.cap)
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
register(SiblingCatchup())
