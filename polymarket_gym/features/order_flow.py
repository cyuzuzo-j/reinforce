"""Volume-weighted order-flow pressure features."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.registry import register

_RANGE_EPS = 1e-9


@register
@dataclass
class ChaikinMoneyFlow:
    """Rolling Chaikin Money Flow: USD-volume-weighted close-location value.

    CLV_t = ((C - L) - (H - C)) / (H - L) in [-1, 1]
    CMF_t = sum_w(CLV * V) / sum_w(V)

    Purely trailing (``.rolling``), so value at t depends only on bars <= t.
    """

    window: int = 20
    name: str = "chaikin_money_flow"

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        high = history_df["high"].astype(float)
        low = history_df["low"].astype(float)
        close = history_df["close"].astype(float)
        volume = history_df["volume_usd"].astype(float).clip(lower=0.0)

        rng = high - low
        # Imputation: a zero-range bar (flat / no trades) carries no location
        # information, so CLV is set to the neutral value 0 instead of 0/0.
        clv = ((close - low) - (high - close)) / rng.where(rng > _RANGE_EPS)
        clv = clv.fillna(0.0).clip(-1.0, 1.0)

        mf = (clv * volume).rolling(self.window, min_periods=1).sum()
        vol_sum = volume.rolling(self.window, min_periods=1).sum()
        # Imputation: zero traded volume in the window -> neutral 0 (no flow);
        # ffill is not used because stale flow would masquerade as fresh pressure.
        cmf = (mf / vol_sum.where(vol_sum > 0.0)).fillna(0.0)

        out = cmf.reindex(window_df.index).to_numpy(dtype=np.float32)
        assert not np.isnan(out).any(), "chaikin_money_flow produced NaN"
        assert out.shape == (len(window_df),), "chaikin_money_flow shape mismatch"
        assert np.all(np.abs(out) <= 1.0 + 1e-6), "chaikin_money_flow out of [-1, 1]"
        window_df[self.name] = out
        return window_df
