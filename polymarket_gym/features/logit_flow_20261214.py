"""Prediction-market-aware features computed in log-odds (logit) space.

Every statistic here is a trailing ``.rolling`` window over ``history_df``,
so the value at bar ``t`` depends only on bars ``<= t``. No global
``.mean()``/``.std()`` is ever taken over the series.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.base import FeatureTransform
from polymarket_gym.features.registry import register

_LOGIT_EPS = 1e-4
_Z_CLIP = 5.0


def logit_returns(close: pd.Series, eps: float = _LOGIT_EPS) -> pd.Series:
    """First difference of log-odds; the first bar has no predecessor -> 0."""
    p = close.astype(float).clip(lower=eps, upper=1.0 - eps)
    logit = np.log(p) - np.log1p(-p)
    # Imputation: the very first diff is undefined; 0 == "no update observed".
    return logit.diff().fillna(0.0)


def trailing_sigma(r: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Causal rolling std; zero (flat market) is mapped to NaN for safe division."""
    sigma = r.rolling(window=window, min_periods=min_periods).std(ddof=1)
    return sigma.where(sigma > 1e-12)


def impute_signal(raw: pd.Series) -> pd.Series:
    """Clip, then forward-fill then zero-fill.

    Forward fill: if sigma is undefined mid-series (flat stretch), carry the
    last observed signal — it only uses the past, so it stays causal.
    Zero fill: warm-up rows before any value exists get the neutral value 0.
    """
    clipped = raw.replace([np.inf, -np.inf], np.nan).clip(-_Z_CLIP, _Z_CLIP)
    return clipped.ffill().fillna(0.0)


def _write_column(
    window_df: pd.DataFrame, name: str, values: pd.Series
) -> pd.DataFrame:
    col = values.reindex(window_df.index).to_numpy(dtype=np.float32)
    assert col.shape == (len(window_df),), f"{name}: shape {col.shape}"
    assert np.isfinite(col).all(), f"{name}: non-finite values after imputation"
    window_df[name] = col
    return window_df


@register
@dataclass
class LogitReturnZ(FeatureTransform):
    """z_t = clip(r_t / sigma_w(r)_t, -5, 5) with r the logit return."""

    window: int = 24
    min_periods: int = 6
    name: str = "logit_return_z"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        r = logit_returns(history_df["close"])
        sigma = trailing_sigma(r, self.window, self.min_periods)
        out = impute_signal(r / sigma)
        assert not out.isnull().any(), "logit_return_z contains NaN"
        assert len(out) == len(history_df), "logit_return_z length mismatch"
        return out

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        return _write_column(window_df, self.name, self.compute(history_df))


@register
@dataclass
class LogitFlowImbalance(FeatureTransform):
    """Volume-weighted logit drift over ``flow_window`` bars, in sigma units.

    F_t = clip(D_t * sqrt(k) / sigma_w(r)_t, -5, 5),
    D_t = sum(w * r) / sum(w) over the last k bars, w = log1p(volume_usd).
    """

    flow_window: int = 12
    vol_window: int = 24
    min_periods: int = 6
    name: str = "logit_flow_imbalance"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        r = logit_returns(history_df["close"])
        w = np.log1p(history_df["volume_usd"].astype(float).clip(lower=0.0))
        k = self.flow_window
        num = (w * r).rolling(window=k, min_periods=1).sum()
        den = w.rolling(window=k, min_periods=1).sum()
        # den == 0 when no volume traded in the window -> drift undefined (NaN).
        drift = num / den.where(den > 1e-12)
        sigma = trailing_sigma(r, self.vol_window, self.min_periods)
        out = impute_signal(drift * np.sqrt(k) / sigma)
        assert not out.isnull().any(), "logit_flow_imbalance contains NaN"
        assert len(out) == len(history_df), "logit_flow_imbalance length mismatch"
        return out

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        return _write_column(window_df, self.name, self.compute(history_df))
