"""Position of the price inside its trailing 7-day range, in log-odds space.

    l_t   = logit(clip(close_t, eps, 1 - eps))
    hi_t  = rollmax_W(l)_t,  lo_t = rollmin_W(l)_t
    out_t = (2 l_t - hi_t - lo_t) / max(hi_t - lo_t, min_width)

+1 is the top of the range, -1 the bottom. Only closes in rows t-W+1 .. t are
used. See ``docs/daily_plans/plan_20261222_channel.md`` for the hypothesis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.base import FeatureTransform
from polymarket_gym.features.registry import register


@dataclass
class LogitChannelPosition(FeatureTransform):
    """Trailing-range position of the log-odds, damped when the range is narrow."""

    window: int = 168
    min_periods: int = 24
    min_width: float = 0.2
    eps: float = 0.005
    name: str = "logit_channel_position"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        """Full causal series for one market, indexed like ``history_df``."""
        # Imputation: carry the last traded price forward, as the bars already do.
        # History holds a single market, so nothing crosses between markets.
        p = history_df["close"].astype(float).ffill().clip(self.eps, 1.0 - self.eps)
        logit = np.log(p) - np.log1p(-p)
        rolling = logit.rolling(window=self.window, min_periods=self.min_periods)
        hi, lo = rolling.max(), rolling.min()
        width = (hi - lo).clip(lower=self.min_width)
        # Imputation: warm-up rows are NaN and become 0. Zero is also mid-range,
        # which is valid here because both mean "at neither extreme, no signal".
        out = ((2.0 * logit - hi - lo) / width).ffill().fillna(0.0)
        # Rounding in logit space can overshoot the bound by one ulp.
        out = out.clip(-1.0, 1.0).astype(np.float32)
        assert len(out) == len(history_df), f"{self.name}: length changed"
        assert not out.isna().any(), f"{self.name}: NaN after imputation"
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
register(LogitChannelPosition())
