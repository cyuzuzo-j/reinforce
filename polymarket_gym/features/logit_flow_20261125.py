"""Volume-weighted log-odds momentum, z-scored with strictly-past statistics.

See ``docs/daily_plans/plan_20261125.md`` for the derivation and the alpha thesis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.registry import register

_PRICE_EPS = 1e-4
_WEIGHT_EPS = 1e-9
_SIGMA_FLOOR = 1e-6


def logit(p: pd.Series, eps: float = _PRICE_EPS) -> pd.Series:
    """Log-odds of a probability series, clipped away from {0, 1} to stay finite."""
    q = p.astype(float).clip(lower=eps, upper=1.0 - eps)
    return np.log(q / (1.0 - q))


def volume_weighted_logit_momentum(
    close: pd.Series, volume_usd: pd.Series, window: int
) -> pd.Series:
    """M_t = sum(w * dlogit) / sum(w) over a trailing ``window`` (causal, rolling)."""
    d_logit = logit(close).diff().fillna(0.0)  # first bar has no prior: zero drift
    weight = np.log1p(volume_usd.astype(float).clip(lower=0.0))
    num = (weight * d_logit).rolling(window, min_periods=1).sum()
    den = weight.rolling(window, min_periods=1).sum().clip(lower=_WEIGHT_EPS)
    return num / den


def causal_expanding_zscore(
    x: pd.Series, min_periods: int, clip: float
) -> pd.Series:
    """z_t = (x_t - mean(x_<t)) / std(x_<t); moments are shifted so x_t never sees itself."""
    mu = x.expanding(min_periods=min_periods).mean().shift(1)
    sigma = x.expanding(min_periods=min_periods).std().shift(1).clip(lower=_SIGMA_FLOOR)
    return ((x - mu) / sigma).clip(lower=-clip, upper=clip)


@register
@dataclass
class LogitFlowZ:
    """Expanding z-score of volume-weighted log-odds momentum (column ``logit_flow_z_20261125``)."""

    window: int = 12
    min_periods: int = 24
    clip: float = 5.0
    name: str = "logit_flow_z_20261125"

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        momentum = volume_weighted_logit_momentum(
            history_df["close"], history_df["volume_usd"], self.window
        )
        z = causal_expanding_zscore(momentum, self.min_periods, self.clip)
        # Imputation: the warm-up rows (< min_periods + 1 bars) are NaN. Forward-fill
        # first so a later gap reuses the last known value (causal), then fill the rest
        # with 0.0, the neutral prior meaning "no abnormal flow".
        z = z.ffill().fillna(0.0)
        values = z.reindex(window_df.index).to_numpy(dtype=np.float32)

        assert values.shape == (len(window_df),), "logit_flow_z_20261125 row count mismatch"
        assert np.isfinite(values).all(), "logit_flow_z_20261125 produced NaN/inf"
        assert (np.abs(values) <= self.clip).all(), "logit_flow_z_20261125 escaped clip bounds"

        window_df[self.name] = values
        return window_df
