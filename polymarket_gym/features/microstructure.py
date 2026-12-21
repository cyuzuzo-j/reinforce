"""Volume-aware microstructure features computed in logit (log-odds) space.

Both transforms are strictly causal: every statistic at bar ``t`` uses only
bars ``<= t`` via ``.rolling()`` / ``.expanding()``. No global (whole-series)
mean or std is ever taken. See ``docs/daily_plans/plan_current.md``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.base import FeatureTransform
from polymarket_gym.features.registry import register

_EPS = 1e-9
_CLIP = 5.0


def logit_returns(close: pd.Series, eps: float = 1e-6) -> pd.Series:
    """One-bar change in log-odds. First bar has no predecessor -> 0.0."""
    p = close.astype(float).clip(eps, 1.0 - eps)
    logit = np.log(p) - np.log1p(-p)
    # Imputation: the very first bar has no prior price, so its return is
    # undefined; a zero return is the neutral "no information" value.
    return logit.diff().fillna(0.0)


def _finalize(values: pd.Series, window_df: pd.DataFrame, fill: float) -> np.ndarray:
    """Align to the window, impute, clip and cast.

    Imputation: forward-fill carries the last valid causal value forward
    (never backward, which would leak), then any leading NaNs from warm-up
    are replaced by ``fill`` (the feature's neutral value).
    """
    aligned = values.reindex(window_df.index).ffill().fillna(fill)
    return aligned.clip(-_CLIP, _CLIP).to_numpy(dtype=np.float32)


def _check(name: str, col: np.ndarray, window_df: pd.DataFrame) -> None:
    assert col.shape == (len(window_df),), f"{name}: shape {col.shape} != {len(window_df)}"
    assert np.isfinite(col).all(), f"{name}: non-finite values after imputation"
    assert (np.abs(col) <= _CLIP).all(), f"{name}: values escape clip bound"


@register
@dataclass
class LogitVolumeWeightedMomentum(FeatureTransform):
    """Volume-weighted logit return over ``window`` bars / rolling logit vol.

    F_t = (Σ r_i V_i / Σ V_i) / std(r over ``vol_window``), clipped to ±5.
    """

    window: int = 12
    vol_window: int = 48
    name: str = "logit_vw_momentum"

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        r = logit_returns(history_df["close"])
        vol = history_df["volume_usd"].astype(float).clip(lower=0.0)
        num = (r * vol).rolling(self.window, min_periods=1).sum()
        den = vol.rolling(self.window, min_periods=1).sum()
        vw_ret = num / (den + _EPS)
        sigma = r.rolling(self.vol_window, min_periods=self.window).std()
        # Imputation: sigma is NaN during warm-up (< window bars) -> signal NaN,
        # resolved in _finalize by ffill then 0.0 (no-signal).
        signal = vw_ret / (sigma + _EPS)
        signal = signal.where(sigma > _EPS)
        col = _finalize(signal, window_df, fill=0.0)
        _check(self.name, col, window_df)
        window_df[self.name] = col
        return window_df


@register
@dataclass
class AmihudIlliquidityZ(FeatureTransform):
    """Expanding z-score of log Amihud illiquidity (|logit return| per USD)."""

    window: int = 24
    scale: float = 1e4
    name: str = "amihud_illiq_z"

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        r = logit_returns(history_df["close"])
        vol = history_df["volume_usd"].astype(float).clip(lower=0.0)
        # +1 USD in the denominator keeps zero-volume (empty) bars finite.
        illiq = (r.abs() / (vol + 1.0)).rolling(self.window, min_periods=1).mean()
        level = np.log1p(self.scale * illiq)
        # Normaliser uses stats up to t-1 only (shift(1)) and needs `window`
        # observations before it is considered valid.
        expanding = level.expanding(min_periods=self.window)
        mu = expanding.mean().shift(1)
        sd = expanding.std().shift(1)
        z = (level - mu) / (sd + _EPS)
        # Imputation: NaN during warm-up (mu/sd undefined) -> ffill then 0.0,
        # i.e. "illiquidity at its historical average".
        z = z.where(sd > _EPS)
        col = _finalize(z, window_df, fill=0.0)
        _check(self.name, col, window_df)
        window_df[self.name] = col
        return window_df
