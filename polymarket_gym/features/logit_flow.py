"""Probability-space features for bounded prediction-market prices.

Both transforms are strictly causal: every statistic at bar ``t`` is computed
from rolling windows that end at (or before) ``t``. No global moments of the
history are ever used, so the value at ``t`` cannot depend on bars after ``t``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.base import FeatureTransform
from polymarket_gym.features.registry import register

_EPS = 1e-6
_CLIP = 5.0


def _impute(series: pd.Series) -> pd.Series:
    """Explicit NaN policy shared by the z-score features.

    1. ``ffill``: if a bar's statistic is undefined (e.g. zero variance) reuse
       the last known causal value — never a future one (no ``bfill``).
    2. ``fillna(0.0)``: remaining warm-up NaNs at the start of history become
       0, the neutral "no information" value of a z-score.
    """
    return series.replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)


def _attach(
    window_df: pd.DataFrame, column: str, values: pd.Series
) -> pd.DataFrame:
    """Align a history-indexed series onto the window and enforce invariants."""
    aligned = values.reindex(window_df.index).to_numpy(dtype=np.float32)
    assert aligned.shape == (len(window_df),), f"{column}: shape {aligned.shape}"
    assert np.isfinite(aligned).all(), f"{column}: non-finite values"
    window_df[column] = aligned
    return window_df


@register
@dataclass
class LogitTrendZ(FeatureTransform):
    """k-bar log-odds momentum divided by causal rolling log-odds volatility."""

    k: int = 6
    vol_window: int = 24
    min_periods: int = 4
    name: str = "logit_trend_z"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        p = history_df["close"].astype(float).clip(_EPS, 1.0 - _EPS)
        logit = np.log(p) - np.log1p(-p)
        step = logit.diff()
        momentum = logit - logit.shift(self.k)
        sigma = step.rolling(self.vol_window, min_periods=self.min_periods).std()
        z = momentum / (sigma * np.sqrt(self.k) + _EPS)
        out = _impute(z).clip(-_CLIP, _CLIP)
        assert len(out) == len(history_df), "logit_trend_z: length drift"
        assert not out.isnull().any(), "logit_trend_z: NaN after imputation"
        return out

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        return _attach(window_df, self.name, self.compute(history_df))


@register
@dataclass
class VolumeSurpriseZ(FeatureTransform):
    """log(1+USD volume) z-scored against the *previous* ``window`` bars."""

    window: int = 48
    min_periods: int = 8
    name: str = "volume_surprise_z"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        v = np.log1p(history_df["volume_usd"].astype(float).clip(lower=0.0))
        roll = v.rolling(self.window, min_periods=self.min_periods)
        # shift(1): baseline excludes bar t, so the surprise is measured
        # against information strictly available before the bar closed.
        mu = roll.mean().shift(1)
        sd = roll.std().shift(1)
        z = (v - mu) / (sd + _EPS)
        out = _impute(z).clip(-_CLIP, _CLIP)
        assert len(out) == len(history_df), "volume_surprise_z: length drift"
        assert not out.isnull().any(), "volume_surprise_z: NaN after imputation"
        return out

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        return _attach(window_df, self.name, self.compute(history_df))
