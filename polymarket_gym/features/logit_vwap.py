"""Logit-space VWAP deviation, normalised by an expanding (causal) volatility.

    L_t = logit(clip(p_t, eps, 1 - eps))
    A_t = sum(v_i * L_i) / sum(v_i)        over the trailing ``window`` bars
    z_t = clip((L_t - A_t) / expanding_std(dL)_t, -clip_z, clip_z)

Every statistic is trailing (``rolling``/``expanding``) so the value at bar
``t`` depends only on bars ``<= t``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.registry import register


def _logit(close: pd.Series, eps: float) -> pd.Series:
    p = close.astype(float).clip(lower=eps, upper=1.0 - eps)
    return np.log(p / (1.0 - p))


def _vwap_anchor(logit: pd.Series, volume: pd.Series, window: int) -> pd.Series:
    """Trailing volume-weighted mean of ``logit``; equal-weight where volume is 0."""
    vol = volume.astype(float).clip(lower=0.0).fillna(0.0)
    num = (logit * vol).rolling(window, min_periods=1).sum()
    den = vol.rolling(window, min_periods=1).sum()
    equal_weight = logit.rolling(window, min_periods=1).mean()
    return (num / den.where(den > 0.0)).fillna(equal_weight)


@register
@dataclass
class LogitVWAPExpZ:
    """Volume-anchored mean-reversion signal in logit (probability) space."""

    window: int = 24
    eps: float = 1e-4
    clip_z: float = 5.0
    name: str = "logit_vwap_expz"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        """Full causal series over ``history_df`` (exposed for leakage tests)."""
        logit = _logit(history_df["close"], self.eps)
        anchor = _vwap_anchor(logit, history_df["volume_usd"], self.window)
        sigma = logit.diff().expanding(min_periods=self.window).std()
        z = (logit - anchor) / sigma.where(sigma > 1e-9)
        # Imputation: warm-up bars (< window returns) and zero-vol regimes are NaN.
        # Forward fill carries the last valid causal value (never a future one);
        # remaining leading NaNs become 0 = "at the anchor", the neutral reading.
        z = z.replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
        return z.clip(-self.clip_z, self.clip_z)

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        z = self.compute(history_df).reindex(window_df.index)
        values = z.to_numpy(dtype=np.float32)
        assert values.shape == (len(window_df),), "logit_vwap_expz length mismatch"
        assert np.isfinite(values).all(), "logit_vwap_expz produced non-finite values"
        assert (np.abs(values) <= self.clip_z).all(), "logit_vwap_expz escaped clip bounds"
        window_df[self.name] = values
        return window_df
