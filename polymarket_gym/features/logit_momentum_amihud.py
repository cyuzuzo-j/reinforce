"""Logit-space features for bounded prediction-market prices.

Both transforms operate on ``history_df`` (every bar observed so far) and use
only ``.rolling()`` / ``.expanding()`` statistics, so the value at bar ``t``
depends exclusively on bars ``<= t``. No global ``.mean()`` / ``.std()``.

See ``docs/daily_plans/plan_20261206.md`` for the derivations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.registry import register

_PROB_EPS = 1e-4
_DIV_EPS = 1e-8
_CLIP = 5.0


def logit_returns(close: pd.Series) -> pd.Series:
    """First difference of log-odds. The first bar has no predecessor -> 0.0."""
    p = close.astype(float).clip(lower=_PROB_EPS, upper=1.0 - _PROB_EPS)
    logit = np.log(p / (1.0 - p))
    return logit.diff().fillna(0.0)


def _impute(series: pd.Series, fill_value: float = 0.0) -> pd.Series:
    """Explicit NaN policy shared by every transform in this module.

    1. ``inf`` -> NaN so a single bad division cannot propagate.
    2. ``ffill``: carry the last *causal* value forward (never backward-fill,
       which would leak future values into the warm-up region).
    3. Remaining leading NaNs (warm-up, before min_periods is satisfied)
       -> ``fill_value``, the neutral "no signal" level.
    """
    return series.replace([np.inf, -np.inf], np.nan).ffill().fillna(fill_value)


def _finalize(
    name: str, values: pd.Series, window_df: pd.DataFrame
) -> np.ndarray:
    out = values.reindex(window_df.index).to_numpy(dtype=np.float32)
    assert out.shape == (len(window_df),), f"{name}: shape {out.shape} != {len(window_df)}"
    assert np.isfinite(out).all(), f"{name}: non-finite values after imputation"
    assert (np.abs(out) <= _CLIP + 1e-6).all(), f"{name}: values escaped clip bounds"
    return out


@register
@dataclass
class LogitMomentumZ:
    """Rolling logit-return drift scaled by causal (expanding) realised vol.

    F_t = clip( sum_{L} r / (sqrt(expanding_mean(r^2)) * sqrt(L) + eps), -5, 5 )
    """

    lookback: int = 12
    min_periods: int = 24
    name: str = "logit_momentum_z_20261206"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        r = logit_returns(history_df["close"])
        drift = r.rolling(self.lookback, min_periods=1).sum()
        sigma = np.sqrt(r.pow(2).expanding(min_periods=self.min_periods).mean())
        z = drift / (sigma * np.sqrt(self.lookback) + _DIV_EPS)
        # Warm-up bars (sigma NaN) -> NaN -> ffill/0.0: "no evidence of drift".
        return _impute(z).clip(-_CLIP, _CLIP)

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        assert "close" in history_df.columns, f"{self.name}: history lacks 'close'"
        values = self.compute(history_df)
        window_df[self.name] = _finalize(self.name, values, window_df)
        return window_df


@register
@dataclass
class AmihudIlliquidityZ:
    """Logit-space Amihud illiquidity, causally z-scored on an expanding window.

    A_t = |r_t| / (volume_usd_t + 1);  x_t = log1p(1e3 * rolling_mean_W(A))
    F_t = clip( (x_t - expanding_mean(x)) / (expanding_std(x) + eps), -5, 5 )
    """

    window: int = 24
    min_periods: int = 24
    name: str = "amihud_illiquidity_z"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        r = logit_returns(history_df["close"])
        vol = history_df["volume_usd"].astype(float).clip(lower=0.0)
        amihud = r.abs() / (vol + 1.0)
        smooth = amihud.rolling(self.window, min_periods=1).mean()
        x = np.log1p(smooth * 1e3)
        mu = x.expanding(min_periods=self.min_periods).mean()
        sd = x.expanding(min_periods=self.min_periods).std()
        z = (x - mu) / (sd + _DIV_EPS)
        # Warm-up bars (mu/sd NaN) -> NaN -> ffill/0.0: "average liquidity".
        return _impute(z).clip(-_CLIP, _CLIP)

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        required = {"close", "volume_usd"}
        assert required <= set(history_df.columns), f"{self.name}: missing {required}"
        values = self.compute(history_df)
        window_df[self.name] = _finalize(self.name, values, window_df)
        return window_df
