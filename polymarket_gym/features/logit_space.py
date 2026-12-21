"""Log-odds-space features for binary prediction-market prices.

Polymarket closes are probabilities in (0, 1). Raw price differences are
compressed near the 0/1 boundaries, so these transforms work on
``L_t = logit(clip(p_t, eps, 1 - eps))`` instead.

Causality contract: every statistic below is either a fixed-length rolling
window or an *expanding* window over ``history_df``, which by construction
only contains bars observed up to the current step. No global (full-sample)
mean/std is ever used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.registry import register

LOGIT_EPS = 1e-3


def logit_close(history_df: pd.DataFrame, eps: float = LOGIT_EPS) -> pd.Series:
    """Map close prices to log-odds, clipping away from the 0/1 singularities."""
    p = history_df["close"].astype(float).clip(lower=eps, upper=1.0 - eps)
    return np.log(p / (1.0 - p))


def impute_causal(series: pd.Series) -> pd.Series:
    """Causal imputation: forward-fill, then zero-fill.

    * ``ffill`` carries the last *observed* value forward (never looks ahead;
      ``bfill`` is deliberately avoided because it would leak future values).
    * Remaining NaNs only exist in the warm-up prefix before the first valid
      value; they are set to 0.0, the neutral "no signal" value for both
      features in this module.
    """
    return series.replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)


def _to_window(series: pd.Series, window_df: pd.DataFrame) -> np.ndarray:
    return series.reindex(window_df.index).to_numpy(dtype=np.float32)


@register
@dataclass
class LogitMomentumZ:
    """Volatility-normalised n-bar log-odds drift (a causal t-statistic).

    Z_t = clip((L_t - L_{t-n}) / (sigma_t * sqrt(n)), -clip, clip), with
    sigma_t = sqrt(expanding mean of (dL)^2) over bars <= t.
    """

    lookback: int = 8
    min_periods: int = 8
    clip: float = 5.0
    name: str = "logit_momentum_z_20261215"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        logit = logit_close(history_df)
        d_logit = logit.diff()
        # Expanding RMS of one-bar log-odds moves: uses only rows <= t.
        sigma = np.sqrt((d_logit**2).expanding(min_periods=self.min_periods).mean())
        drift = logit - logit.shift(self.lookback)
        z = drift / (sigma.replace(0.0, np.nan) * np.sqrt(self.lookback))
        return impute_causal(z).clip(-self.clip, self.clip)

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        values = _to_window(self.compute(history_df), window_df)
        assert values.shape == (len(window_df),), "length mismatch vs window"
        assert np.isfinite(values).all(), "logit_momentum_z produced NaN/inf"
        assert (np.abs(values) <= self.clip + 1e-6).all(), "z outside clip bounds"
        window_df[self.name] = values
        return window_df


@register
@dataclass
class LogitEfficiencyRatio:
    """Signed Kaufman efficiency ratio of the log-odds path, in [-1, 1].

    ER_t = (L_t - L_{t-n}) / sum_{i=t-n+1..t} |L_i - L_{i-1}|.
    +1 = perfectly monotone drift up, -1 = down, ~0 = choppy noise.
    """

    lookback: int = 16
    name: str = "logit_efficiency_ratio"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        logit = logit_close(history_df)
        net = logit - logit.shift(self.lookback)
        abs_moves = logit.diff().abs()
        path = abs_moves.rolling(self.lookback, min_periods=self.lookback).sum()
        # Flat market (path == 0) -> undefined ER -> NaN -> imputed below.
        er = net / path.replace(0.0, np.nan)
        return impute_causal(er).clip(-1.0, 1.0)

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        values = _to_window(self.compute(history_df), window_df)
        assert values.shape == (len(window_df),), "length mismatch vs window"
        assert np.isfinite(values).all(), "logit_efficiency_ratio produced NaN/inf"
        assert (np.abs(values) <= 1.0 + 1e-6).all(), "ER outside [-1, 1]"
        window_df[self.name] = values
        return window_df
