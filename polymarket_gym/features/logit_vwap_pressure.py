"""Logit-space VWAP-vs-close pressure, causally standardised.

See ``docs/daily_plans/plan_current.md`` for the derivation and hypothesis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.registry import register


def _logit(p: pd.Series, eps: float) -> pd.Series:
    """Log-odds of a probability, clipped into the open interval (eps, 1-eps)."""
    q = p.astype(float).clip(lower=eps, upper=1.0 - eps)
    return np.log(q / (1.0 - q))


def raw_logit_gap(history_df: pd.DataFrame, eps: float) -> pd.Series:
    """``logit(close) - logit(vwap)`` per bar; 0 on bars without volume.

    Imputation: a bar with ``volume_tokens == 0`` has no VWAP. Its gap is set to
    0 (no trades => no intrabar pressure). We deliberately do NOT forward-fill
    here: carrying a stale gap into idle bars would fabricate order-flow signal.
    """
    tokens = history_df["volume_tokens"].astype(float)
    usd = history_df["volume_usd"].astype(float)
    vwap = (usd / tokens.where(tokens > 0.0)).astype(float)
    gap = _logit(history_df["close"], eps) - _logit(vwap, eps)
    gap = gap.where(vwap.notna())
    gap = gap.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    assert not gap.isna().any(), "raw logit gap contains NaN after imputation"
    assert len(gap) == len(history_df), "raw logit gap length mismatch"
    return gap


def rolling_zscore(x: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Trailing-window z-score. Uses only bars <= t (no global statistics).

    Imputation: warm-up bars (< min_periods) and zero-variance windows yield
    NaN; we forward-fill (last valid causal value) and then zero-fill whatever
    remains at the very start of history (neutral prior).
    """
    roll = x.rolling(window=window, min_periods=min_periods)
    mu = roll.mean()
    sd = roll.std(ddof=0)
    z = (x - mu) / sd.where(sd > 1e-9)
    return z.ffill().fillna(0.0)


@dataclass
class LogitVWAPPressure:
    """Rolling z-score of ``logit(close) - logit(VWAP)`` (intrabar order-flow pressure)."""

    window: int = 48
    min_periods: int = 8
    eps: float = 1e-4
    clip: float = 5.0
    name: str = "logit_vwap_pressure"

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        gap = raw_logit_gap(history_df, self.eps)
        z = rolling_zscore(gap, self.window, self.min_periods)
        z = z.clip(lower=-self.clip, upper=self.clip).astype(np.float32)
        values = z.reindex(window_df.index).to_numpy()
        assert values.shape == (len(window_df),), "feature/window shape mismatch"
        assert np.isfinite(values).all(), "logit_vwap_pressure produced non-finite values"
        window_df[self.name] = values
        return window_df


# Registry pattern: register a default instance while keeping the class itself
# importable, so callers/tests can construct variants with other hyper-params.
register(LogitVWAPPressure())
