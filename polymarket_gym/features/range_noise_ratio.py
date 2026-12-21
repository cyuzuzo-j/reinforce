"""Range-vs-drift volatility ratio (Parkinson / close-to-close), trailing window.

See ``docs/daily_plans/plan_current.md`` for the derivation and hypothesis.

    P_t  = (ln H_t - ln L_t)^2 / (4 ln 2)       per-bar Parkinson variance
    r_t  = ln C_t - ln C_{t-1}
    NR_t = ln((rollmean_W(P) + d) / (rollmean_W(r^2) + d))

Only ``.rolling(W)`` statistics over ``history_df`` are used, so the value at
bar t depends on bars <= t alone; no global moments of the series are taken.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.registry import register

_PARKINSON_K = 1.0 / (4.0 * np.log(2.0))
_PRICE_FLOOR = 1e-6


def parkinson_variance(history_df: pd.DataFrame) -> pd.Series:
    """Per-bar Parkinson variance estimate from the high/low range."""
    high = history_df["high"].astype(float).clip(lower=_PRICE_FLOOR)
    low = history_df["low"].astype(float).clip(lower=_PRICE_FLOOR)
    hl = np.log(high) - np.log(low)
    # Imputation: a malformed bar (high < low) is treated as zero range.
    return (hl.clip(lower=0.0) ** 2) * _PARKINSON_K


def close_to_close_sq(history_df: pd.DataFrame) -> pd.Series:
    """Squared one-bar close-to-close log return. The first bar has no prior close, so it gets 0."""
    close = history_df["close"].astype(float).clip(lower=_PRICE_FLOOR)
    r = np.log(close).diff()
    # Imputation: the very first bar has no predecessor -> 0 return (no drift info).
    return (r**2).fillna(0.0)


@dataclass
class RangeNoiseRatio:
    """Log ratio of trailing range-based variance to trailing close-to-close variance.

    > 0 : churning (wide intrabar ranges, closes do not travel) -> mean reversion.
    < 0 : travelling (closes jump more than ranges imply) -> information flow.
    """

    window: int = 24
    min_periods: int = 8
    delta: float = 1e-10
    clip: float = 5.0
    name: str = "range_noise_ratio"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        """Full causal series indexed like ``history_df``."""
        park = parkinson_variance(history_df)
        cc = close_to_close_sq(history_df)
        roll_p = park.rolling(window=self.window, min_periods=self.min_periods).mean()
        roll_c = cc.rolling(window=self.window, min_periods=self.min_periods).mean()
        ratio = np.log((roll_p + self.delta) / (roll_c + self.delta))
        # Imputation: windows where both variances are zero (idle market) are
        # neutral by definition (no range, no drift) -> NaN so they are filled
        # below. Warm-up bars (< min_periods) are NaN too. We forward-fill (the
        # last causally known value) and then 0-fill the start of history.
        idle = (roll_p <= 0.0) & (roll_c <= 0.0)
        ratio = ratio.mask(idle).replace([np.inf, -np.inf], np.nan)
        ratio = ratio.ffill().fillna(0.0)
        out = ratio.clip(lower=-self.clip, upper=self.clip).astype(np.float32)
        assert len(out) == len(history_df), "range_noise_ratio: length drift"
        assert not out.isnull().any(), "range_noise_ratio: NaN after imputation"
        return out

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        values = self.compute(history_df).reindex(window_df.index).to_numpy(dtype=np.float32)
        assert values.shape == (len(window_df),), "range_noise_ratio: shape mismatch"
        assert np.isfinite(values).all(), "range_noise_ratio: non-finite values"
        window_df[self.name] = values
        return window_df


# Registry pattern: register a default instance and keep the class importable so
# tests and A/B scripts can build variants with other hyper-parameters.
register(RangeNoiseRatio())
