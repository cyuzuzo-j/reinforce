"""Probability-aware, volume-weighted features for binary prediction markets.

Both transforms are strictly causal: every statistic is a trailing
``.rolling()`` window over ``history_df`` (bars observed so far). No global
``.mean()``/``.std()`` over the episode is ever taken.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.registry import register

_LOGIT_EPS = 1e-4
_SIGMA_FLOOR = 1e-6


def _logit(close: pd.Series) -> pd.Series:
    """Log-odds of the YES price, clipped away from {0, 1} to stay finite."""
    p = close.astype(float).clip(_LOGIT_EPS, 1.0 - _LOGIT_EPS)
    return np.log(p / (1.0 - p))


def _impute_causal(values: pd.Series) -> pd.Series:
    """Imputation policy shared by both transforms.

    1. ``ffill``: a NaN arises when a trailing window has zero USD volume
       (empty VWAP denominator). Carrying the last valid value forward only
       uses information already observed, so it cannot leak the future.
    2. ``fillna(0)``: remaining NaNs are the warm-up prefix with no valid
       value yet; 0 is the neutral reading ("at consensus" / "balanced flow").
    """
    return values.replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)


def _to_window(values: pd.Series, window_df: pd.DataFrame) -> np.ndarray:
    return values.reindex(window_df.index).to_numpy(dtype=np.float32)


@register
@dataclass
class LogitVWAPDeviation:
    """Z-scored distance of the current log-odds from the rolling log-odds VWAP.

    d_t = logit(p_t) - sum(v_i * logit(p_i)) / sum(v_i)   over the last ``vwap_window``
    z_t = clip(d_t / rolling_std(d, ``z_window``), -clip, clip)
    """

    vwap_window: int = 24
    z_window: int = 168
    z_min_periods: int = 8
    clip: float = 5.0
    name: str = "logit_vwap_z"

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        logit = _logit(history_df["close"])
        vol = history_df["volume_usd"].astype(float).clip(lower=0.0)
        num = (vol * logit).rolling(self.vwap_window, min_periods=1).sum()
        den = vol.rolling(self.vwap_window, min_periods=1).sum()
        vwap = num / den.where(den > 0.0)  # zero-volume window -> NaN, imputed below
        dev = logit - vwap
        sigma = dev.rolling(self.z_window, min_periods=self.z_min_periods).std()
        z = dev / sigma.clip(lower=_SIGMA_FLOOR)
        z = _impute_causal(z).clip(-self.clip, self.clip)

        out = _to_window(z, window_df)
        assert out.shape == (len(window_df),), f"{self.name}: shape {out.shape}"
        assert np.isfinite(out).all(), f"{self.name}: non-finite values"
        assert np.abs(out).max(initial=0.0) <= self.clip + 1e-6, f"{self.name}: unclipped"
        window_df[self.name] = out
        return window_df


@register
@dataclass
class SignedFlowImbalance:
    """Tick-rule signed USD-volume imbalance over the last ``window`` bars, in [-1, 1].

    s_t = sign(logit_t - logit_{t-1});  FI_t = sum(s_i * v_i) / sum(v_i)
    """

    window: int = 12
    name: str = "signed_flow_imbalance"

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        logit = _logit(history_df["close"])
        # First bar has no predecessor -> diff is NaN -> sign 0 (no tick direction).
        tick = np.sign(logit.diff().fillna(0.0))
        vol = history_df["volume_usd"].astype(float).clip(lower=0.0)
        signed = (tick * vol).rolling(self.window, min_periods=1).sum()
        total = vol.rolling(self.window, min_periods=1).sum()
        fi = signed / total.where(total > 0.0)  # zero-volume window -> NaN, imputed below
        fi = _impute_causal(fi).clip(-1.0, 1.0)

        out = _to_window(fi, window_df)
        assert out.shape == (len(window_df),), f"{self.name}: shape {out.shape}"
        assert np.isfinite(out).all(), f"{self.name}: non-finite values"
        assert (np.abs(out) <= 1.0 + 1e-6).all(), f"{self.name}: out of [-1, 1]"
        window_df[self.name] = out
        return window_df
