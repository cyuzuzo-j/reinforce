"""Volatility-normalised momentum in log-odds space.

Polymarket YES prices are probabilities in (0, 1). Momentum measured in raw or
log price is mechanically compressed near the bounds, so this feature maps the
price to log-odds first and then expresses k-bar momentum as a t-statistic
against the trailing (strictly causal) volatility of log-odds returns.

    l_t = ln(p_t / (1 - p_t))
    r_t = l_t - l_{t-1}
    M_t = sum_{i<k} r_{t-i}
    s_t = rolling_std(r, n)[t]
    z_t = clip(M_t / (s_t * sqrt(k) + delta), -clip, clip)

Only ``rolling`` windows are used — no global statistics — so the value at row
t is a function of ``close[:t+1]`` only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.registry import register


def logit_returns(closes: pd.Series, eps: float) -> pd.Series:
    """One-bar log-odds returns; the first bar has no predecessor and is 0."""
    p = closes.astype(float).clip(lower=eps, upper=1.0 - eps)
    log_odds = np.log(p) - np.log1p(-p)
    # Imputation: the first diff is undefined (no prior bar) -> 0 = "no move".
    return log_odds.diff().fillna(0.0)


@register
@dataclass
class LogitMomentumZ:
    """k-bar log-odds momentum divided by its trailing volatility (t-stat)."""

    horizon: int = 6
    vol_window: int = 48
    min_periods: int = 12
    eps: float = 1e-4
    delta: float = 1e-6
    clip: float = 5.0
    name: str = "logit_momentum_z_20261216"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        """Full-history causal series (exposed for leakage tests)."""
        r = logit_returns(history_df["close"], self.eps)
        momentum = r.rolling(self.horizon, min_periods=1).sum()
        sigma = r.rolling(self.vol_window, min_periods=self.min_periods).std(ddof=1)
        z = momentum / (sigma * np.sqrt(self.horizon) + self.delta)
        # Imputation: warm-up rows (< min_periods bars) have undefined sigma -> NaN.
        # Forward-fill carries the last *past* valid value (never a future one);
        # the remaining leading NaNs are zero-filled = neutral "no signal".
        z = z.ffill().fillna(0.0).clip(-self.clip, self.clip)
        return z

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        z = self.compute(history_df)
        values = z.reindex(window_df.index).to_numpy(dtype=np.float32)
        assert values.shape == (len(window_df),), "feature length must match window"
        assert np.isfinite(values).all(), "logit_momentum_z produced non-finite values"
        assert (np.abs(values) <= self.clip).all(), "logit_momentum_z escaped clip bounds"
        window_df[self.name] = values
        return window_df
