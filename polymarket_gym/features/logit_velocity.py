"""Volatility-normalised log-odds velocity for bounded prediction-market prices.

See ``docs/daily_plans/plan_2026-11-29.md`` for the derivation and hypothesis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.registry import register


def causal_logit_velocity_z(
    closes: pd.Series,
    k: int = 6,
    vol_window: int = 48,
    vol_min_periods: int = 8,
    eps: float = 1e-4,
    clip: float = 5.0,
) -> pd.Series:
    """Return ``z_t = clip((l_t - l_{t-k}) / (sigma_t * sqrt(k) + 1e-6), +-clip)``.

    ``l`` is the log-odds of ``closes``; ``sigma_t`` is the std of one-bar
    log-odds increments over a *trailing* window (expanding fallback during
    warm-up). Every statistic at bar t uses bars <= t only.
    """
    p = closes.astype(float).clip(eps, 1.0 - eps)
    logit = np.log(p / (1.0 - p))
    incr = logit.diff()
    velocity = logit - logit.shift(k)

    rolling_sigma = incr.rolling(window=vol_window, min_periods=vol_min_periods).std()
    expanding_sigma = incr.expanding(min_periods=2).std()
    # Imputation for sigma: prefer the trailing-window estimate; during warm-up
    # use the expanding (still strictly causal) estimate.
    sigma = rolling_sigma.fillna(expanding_sigma)

    z = velocity / (sigma * np.sqrt(k) + 1e-6)
    z = z.clip(-clip, clip)
    # Imputation for z: forward-fill carries the last causal value across any
    # gap; remaining leading NaNs (first k bars / <2 increments) become 0.0,
    # i.e. "no directional signal" during warm-up.
    z = z.ffill().fillna(0.0)
    return z.astype(np.float32)


@register
@dataclass
class LogitVelocityZ:
    """k-bar log-odds change, normalised by trailing log-odds increment vol."""

    k: int = 6
    vol_window: int = 48
    vol_min_periods: int = 8
    clip: float = 5.0
    name: str = "logit_velocity_z"

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        z = causal_logit_velocity_z(
            history_df["close"],
            k=self.k,
            vol_window=self.vol_window,
            vol_min_periods=self.vol_min_periods,
            clip=self.clip,
        )
        assert len(z) == len(history_df), "feature length must match history length"
        values = z.reindex(window_df.index).to_numpy()
        assert not np.isnan(values).any(), "logit_velocity_z produced NaNs"
        assert np.all(np.abs(values) <= self.clip + 1e-6), "logit_velocity_z exceeded clip"
        window_df[self.name] = values
        return window_df
