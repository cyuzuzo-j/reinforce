"""Volume-weighted logit flow, z-scored with causal expanding statistics.

See ``docs/daily_plans/plan_20261211.md`` for the derivation and hypothesis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.base import FeatureTransform
from polymarket_gym.features.registry import register

_DENOM_EPS = 1e-9


def logit_increments(close: pd.Series, eps: float) -> pd.Series:
    """Per-bar change in log-odds; the first bar has no predecessor so it is 0."""
    p = close.astype(float).clip(lower=eps, upper=1.0 - eps)
    logit = np.log(p / (1.0 - p))
    return logit.diff().fillna(0.0)


def volume_weighted_flow(d_logit: pd.Series, volume: pd.Series, window: int) -> pd.Series:
    """Trailing ``window``-bar volume-weighted mean of logit increments.

    Zero-volume bars (empty bars carried forward by ``build_bars``) contribute
    nothing to numerator or denominator; a window with no volume yields 0.
    """
    vol = volume.astype(float).clip(lower=0.0).fillna(0.0)
    num = (d_logit * vol).rolling(window, min_periods=1).sum()
    den = vol.rolling(window, min_periods=1).sum()
    return num / (den + _DENOM_EPS)


def expanding_zscore(x: pd.Series, min_periods: int, clip: float) -> pd.Series:
    """Causal z-score: stats at row t use only rows <= t (no global moments).

    Imputation: rows before ``min_periods`` and rows with ~zero dispersion are
    NaN; those are forward-filled (carry last causal value), and any leading
    NaNs left are zero-filled (0 is the neutral z-score).
    """
    mu = x.expanding(min_periods=min_periods).mean()
    sd = x.expanding(min_periods=min_periods).std(ddof=0)
    z = (x - mu) / sd.where(sd > _DENOM_EPS)
    return z.ffill().fillna(0.0).clip(lower=-clip, upper=clip)


@dataclass
class LogitVolumeFlowZ(FeatureTransform):
    """Expanding z-score of the volume-weighted log-odds drift over ``window`` bars."""

    window: int = 12
    min_periods: int = 24
    clip: float = 5.0
    eps: float = 1e-4
    name: str = "logit_flow_z"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        """Full-history series; row t depends only on history rows <= t."""
        d_logit = logit_increments(history_df["close"], self.eps)
        flow = volume_weighted_flow(d_logit, history_df["volume_usd"], self.window)
        z = expanding_zscore(flow, self.min_periods, self.clip)
        assert len(z) == len(history_df), "flow z-score changed history length"
        assert not z.isnull().any(), "flow z-score contains NaN after imputation"
        return z

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        z = self.compute(history_df).reindex(window_df.index)
        values = z.to_numpy(dtype=np.float32)
        assert values.shape == (len(window_df),), "window/history index misaligned"
        assert np.isfinite(values).all(), "non-finite logit_flow_z in window"
        assert float(np.abs(values).max(initial=0.0)) <= self.clip, "clip bound violated"
        window_df[self.name] = values
        return window_df


# Registered as an instance so the class itself stays importable for tests
# and hyper-parameter variants (``register`` returns the instance it stores).
LOGIT_FLOW_Z = register(LogitVolumeFlowZ())
