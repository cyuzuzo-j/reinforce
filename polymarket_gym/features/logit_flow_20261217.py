"""Logit-space, volume-aware features with causal (expanding) normalisation.

Polymarket prices are probabilities bounded in (0, 1). Working in logit space
removes boundary compression so that moves near 0/1 are comparable to moves
near 0.5. Every stateful normalisation below uses only ``expanding`` or
``rolling`` windows over ``history_df`` — never global statistics — so the
value at bar ``t`` depends exclusively on bars ``<= t``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.registry import register

_EPS = 1e-6
_STD_FLOOR = 1e-9
_Z_CLIP = 5.0


def logit(p: pd.Series) -> pd.Series:
    """Element-wise log-odds with clipping so the boundaries stay finite."""
    q = p.astype(float).clip(_EPS, 1.0 - _EPS)
    return np.log(q / (1.0 - q))


def expanding_zscore(x: pd.Series, min_periods: int) -> pd.Series:
    """Causal z-score: stats at ``t`` use only ``x[0..t]`` (no look-ahead).

    Imputation: bars before ``min_periods`` (warm-up) and bars with a
    degenerate std (< 1e-9, e.g. a flat market) are undefined; they are set
    to 0.0, i.e. "no deviation from the running mean", the neutral value.
    """
    mu = x.expanding(min_periods=min_periods).mean()
    sd = x.expanding(min_periods=min_periods).std(ddof=0)
    z = (x - mu) / sd.where(sd > _STD_FLOOR)
    return z.clip(-_Z_CLIP, _Z_CLIP).fillna(0.0)


def _to_window(series: pd.Series, window_df: pd.DataFrame) -> np.ndarray:
    """Align a history-indexed series to the window, imputing gaps causally.

    Forward-fill first (carry last known value; never backward, which would
    leak), then zero-fill anything still missing (leading warm-up bars).
    """
    aligned = series.ffill().fillna(0.0).reindex(window_df.index)
    out = aligned.ffill().fillna(0.0).to_numpy(dtype=np.float32)
    assert out.shape == (len(window_df),), "feature length must match window"
    assert np.isfinite(out).all(), "feature contains NaN/inf after imputation"
    return out


@register
@dataclass
class LogitVWAPGap:
    """Expanding z-score of ``logit(close) - logit(rolling VWAP)``.

    VWAP over ``window`` bars = sum(volume_usd) / sum(volume_tokens). Bars
    with zero token volume make the ratio undefined; such VWAP values are
    forward-filled from the last traded bar, then fall back to ``close``.
    """

    window: int = 24
    min_periods: int = 8
    name: str = "logit_vwap_gap"

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        close = history_df["close"].astype(float)
        usd = history_df["volume_usd"].astype(float).rolling(self.window, min_periods=1).sum()
        tok = history_df["volume_tokens"].astype(float).rolling(self.window, min_periods=1).sum()
        vwap = (usd / tok.where(tok > 0.0)).ffill().fillna(close)
        gap = logit(close) - logit(vwap)
        feat = expanding_zscore(gap, self.min_periods)

        assert not feat.isnull().any(), "logit_vwap_gap has NaNs"
        assert len(feat) == len(history_df), "logit_vwap_gap length mismatch"
        window_df[self.name] = _to_window(feat, window_df)
        return window_df


@register
@dataclass
class VolumeConfirmedLogitMomentum:
    """Expanding z-score of ``Δ_k logit(close) * ln(1 + relative volume)``.

    Relative volume = ``volume_usd / rolling-mean(volume_usd, window)``. A
    zero rolling mean (no trades yet) leaves it undefined; it is imputed as
    0, i.e. "no volume confirmation". The first ``k`` momentum values are
    undefined (no ``t-k`` bar) and imputed as 0, i.e. "no move".
    """

    k: int = 6
    window: int = 24
    min_periods: int = 8
    name: str = "volume_confirmed_logit_mom"

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        lo = logit(history_df["close"])
        mom = lo.diff(self.k).fillna(0.0)
        usd = history_df["volume_usd"].astype(float).clip(lower=0.0)
        avg = usd.rolling(self.window, min_periods=1).mean()
        rel_vol = np.log1p(usd / avg.where(avg > 0.0)).fillna(0.0)
        feat = expanding_zscore(mom * rel_vol, self.min_periods)

        assert not feat.isnull().any(), "volume_confirmed_logit_mom has NaNs"
        assert len(feat) == len(history_df), "volume_confirmed_logit_mom length mismatch"
        window_df[self.name] = _to_window(feat, window_df)
        return window_df
