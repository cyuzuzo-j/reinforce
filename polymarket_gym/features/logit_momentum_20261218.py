"""Volatility-normalised momentum in log-odds (logit) space.

Polymarket YES prices are probabilities bounded in (0, 1). Belief updates are
additive in log-odds, so momentum measured on ``logit(p)`` treats a move from
0.95 -> 0.97 as the large information event it is, while price-space momentum
would call it tiny. Dividing by a *trailing* volatility of logit increments
turns the momentum into a t-statistic-like, market-agnostic quantity.

Every statistic is causal (``diff`` / ``rolling`` over history up to and
including bar t); no global ``mean``/``std`` over the episode is used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.base import FeatureTransform
from polymarket_gym.features.registry import register

COLUMN = "logit_momentum_z_20261218"


def logit_momentum_z(
    closes: pd.Series,
    *,
    lookback: int,
    vol_window: int,
    min_periods: int,
    eps: float,
    clip: float,
) -> pd.Series:
    """Causal logit-momentum z-score for a close-price series (see module doc)."""
    p = closes.astype(float).clip(lower=eps, upper=1.0 - eps)
    logit = np.log(p / (1.0 - p))
    # First increment has no predecessor -> 0 (no observed belief change yet).
    d_logit = logit.diff().fillna(0.0)
    momentum = d_logit.rolling(lookback, min_periods=1).sum()
    sigma = d_logit.rolling(vol_window, min_periods=min_periods).std()
    # Imputation: during warm-up sigma is NaN. Forward-fill carries the last
    # known causal volatility (never a future one); any remaining leading NaN
    # yields NaN z, which is zero-filled below = "no evidence of a trend".
    sigma = sigma.ffill()
    z = momentum / (sigma * np.sqrt(lookback) + 1e-6)
    z = z.replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    return z.clip(lower=-clip, upper=clip)


@register
@dataclass
class LogitMomentumZ(FeatureTransform):
    """k-bar logit momentum divided by trailing rolling std of logit increments."""

    lookback: int = 8
    vol_window: int = 48
    min_periods: int = 8
    eps: float = 0.01
    clip: float = 5.0
    name: str = COLUMN

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        z = logit_momentum_z(
            history_df["close"],
            lookback=self.lookback,
            vol_window=self.vol_window,
            min_periods=self.min_periods,
            eps=self.eps,
            clip=self.clip,
        )
        values = z.reindex(window_df.index).to_numpy(dtype=np.float32)
        assert values.shape == (len(window_df),), "row count must be preserved"
        assert np.isfinite(values).all(), "logit_momentum_z produced NaN/inf"
        assert (np.abs(values) <= self.clip + 1e-6).all(), "clip bound violated"
        window_df[COLUMN] = values
        return window_df
