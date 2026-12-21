"""Volume-weighted logit drift z-score (``logit_flow_z_20261203``).

Polymarket YES prices are implied probabilities, so raw price differences are
heteroskedastic across the [0, 1] range. This feature works in log-odds space,
weights each bar's logit increment by its USD volume, and scales the result by
a *trailing* volatility of logit increments. Every statistic is a causal
rolling window ending at the current bar: no global mean/std is ever used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.registry import register

_DENOM_EPS = 1e-8


def logit_increments(close: pd.Series, prob_eps: float) -> pd.Series:
    """Return Δlogit(p_t) with the first increment imputed to 0.

    Imputation: ``diff`` leaves bar 0 undefined (no predecessor); a zero
    increment is the neutral "no information" value and uses no future data.
    """
    p = close.astype(float).clip(lower=prob_eps, upper=1.0 - prob_eps)
    logit = np.log(p) - np.log1p(-p)
    return logit.diff().fillna(0.0)


def logit_flow_zscore(
    history_df: pd.DataFrame,
    drift_window: int,
    vol_window: int,
    vol_min_periods: int,
    prob_eps: float,
    clip: float,
) -> pd.Series:
    """Causal z-score of volume-weighted logit drift over the full history."""
    d_logit = logit_increments(history_df["close"], prob_eps)
    # Negative/NaN volume is treated as "no participation" (weight 0).
    vol = history_df["volume_usd"].astype(float).clip(lower=0.0).fillna(0.0)

    num = (vol * d_logit).rolling(drift_window, min_periods=1).sum()
    den = vol.rolling(drift_window, min_periods=1).sum()
    # Zero-volume windows carry no flow information -> drift 0 (not NaN).
    drift = (num / den.where(den > _DENOM_EPS)).fillna(0.0)

    sigma = d_logit.rolling(vol_window, min_periods=vol_min_periods).std()
    # Warm-up imputation: before ``vol_min_periods`` bars sigma is NaN. Forward
    # fill carries the last causal estimate across any interior gap; remaining
    # leading NaNs are zero-filled, which yields z = 0 via the guarded divide.
    sigma = sigma.ffill().fillna(0.0)
    z = drift / sigma.where(sigma > _DENOM_EPS)
    return z.fillna(0.0).clip(lower=-clip, upper=clip)


@dataclass
class LogitFlowZScore:
    """Volume-weighted logit drift divided by trailing logit volatility."""

    drift_window: int = 12
    vol_window: int = 48
    vol_min_periods: int = 8
    prob_eps: float = 1e-4
    clip: float = 5.0
    name: str = "logit_flow_z_20261203"

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        assert self.drift_window >= 1 and self.vol_window >= 2, "invalid window sizes"
        z = logit_flow_zscore(
            history_df,
            self.drift_window,
            self.vol_window,
            self.vol_min_periods,
            self.prob_eps,
            self.clip,
        )
        values = z.reindex(window_df.index).to_numpy(dtype=np.float32)
        assert values.shape == (len(window_df),), "row count mismatch vs window"
        assert np.isfinite(values).all(), "logit_flow_z_20261203 produced NaN/inf"
        assert np.abs(values).max(initial=0.0) <= self.clip, "clip bound violated"
        window_df[self.name] = values
        return window_df


# Register a default-parameter instance while keeping the class constructible
# for hyperparameter sweeps (``@register`` on the class would rebind the name).
register(LogitFlowZScore())
