"""Probability-aware features for bounded (0, 1) prediction-market prices.

Both transforms are strictly causal: every statistic at row ``t`` is derived
from ``history_df`` rows ``<= t`` via ``rolling`` / ``expanding`` windows.
No global (episode-wide) mean/std is ever used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.registry import register

_Z_CLIP = 5.0


def _impute_and_bound(raw: pd.Series) -> pd.Series:
    """Map +-inf to NaN, forward-fill, zero-fill the warm-up, clip to +-5.

    Imputation logic:
      * ``ffill`` carries the last *observed* (causal) value forward, so a
        transient NaN (e.g. zero rolling variance) does not reset the signal.
      * Remaining leading NaNs belong to the warm-up period where the rolling
        / expanding statistic is undefined; 0.0 is the neutral z-score.
    """
    clean = raw.replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    return clean.clip(-_Z_CLIP, _Z_CLIP)


def _attach(window_df: pd.DataFrame, series: pd.Series, col: str) -> pd.DataFrame:
    """Align a full-history series to the window and run output invariants."""
    values = series.reindex(window_df.index).to_numpy(dtype=np.float32)
    assert values.shape == (len(window_df),), f"{col}: shape {values.shape}"
    assert np.isfinite(values).all(), f"{col}: non-finite values after imputation"
    assert (np.abs(values) <= _Z_CLIP + 1e-6).all(), f"{col}: out of bounds"
    window_df[col] = values
    return window_df


@dataclass
class LogitMomentumZ:
    """Volatility-standardised momentum of the log-odds of the YES price.

    z_t = clip( sum_{i<k} dlogit_{t-i} / (std_w(dlogit)_t * sqrt(k) + delta), +-5 )
    """

    k: int = 8
    vol_window: int = 48
    min_periods: int = 8
    eps: float = 1e-4
    delta: float = 1e-6
    name: str = "logit_momentum_z_20261128"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        assert "close" in history_df.columns, "logit_momentum_z_20261128 requires `close`"
        p = history_df["close"].astype(float).clip(self.eps, 1.0 - self.eps)
        logit = np.log(p / (1.0 - p))
        d = logit.diff().fillna(0.0)  # first bar has no predecessor -> 0 change
        mom = d.rolling(window=self.k, min_periods=1).sum()
        vol = d.rolling(window=self.vol_window, min_periods=self.min_periods).std()
        # NaN vol (warm-up) -> NaN z -> imputed to 0 by _impute_and_bound
        z = mom / (vol * np.sqrt(self.k) + self.delta)
        out = _impute_and_bound(z)
        assert len(out) == len(history_df), "logit_momentum_z_20261128 length mismatch"
        assert not out.isnull().any(), "logit_momentum_z_20261128 contains NaN"
        return out

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        return _attach(window_df, self.compute(history_df), self.name)


@dataclass
class SignedFlowZ:
    """Expanding-window z-score of rolling signed log-volume (order-flow proxy).

    f_t = sign(dp_t) * log1p(volume_usd_t);  F_t = sum_{i<h} f_{t-i}
    z_t = clip( (F_t - expanding_mean(F)_t) / (expanding_std(F)_t + delta), +-5 )
    """

    horizon: int = 6
    min_periods: int = 12
    delta: float = 1e-6
    name: str = "signed_flow_z"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        required = {"close", "volume_usd"}
        assert required.issubset(history_df.columns), f"signed_flow_z needs {required}"
        sign = np.sign(history_df["close"].astype(float).diff()).fillna(0.0)
        vol = np.log1p(history_df["volume_usd"].astype(float).clip(lower=0.0))
        flow = (sign * vol).rolling(window=self.horizon, min_periods=1).sum()
        expanding = flow.expanding(min_periods=self.min_periods)
        # Expanding stats at t use flow_0..flow_t only (causal).
        z = (flow - expanding.mean()) / (expanding.std() + self.delta)
        out = _impute_and_bound(z)
        assert len(out) == len(history_df), "signed_flow_z length mismatch"
        assert not out.isnull().any(), "signed_flow_z contains NaN"
        return out

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        return _attach(window_df, self.compute(history_df), self.name)


# Register default-parameter instances; the classes themselves stay importable
# so tests / sweeps can construct variants without touching the registry.
register(LogitMomentumZ())
register(SignedFlowZ())
