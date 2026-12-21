"""Causally normalised momentum in log-odds space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.registry import register

_P_EPS = 1e-4
_Z_CLIP = 5.0


@register
@dataclass
class LogitMomentumZ:
    """Rolling log-odds momentum divided by its causal (expanding) RMS scale.

    l_t = logit(p_t);  M_t = sum_{k} diff(l);  sigma_t = sqrt(expanding_mean(diff(l)^2))
    Z_t = clip(M_t / (sigma_t * sqrt(k)), -5, 5)

    Only ``.rolling`` / ``.expanding`` statistics are used, so Z_t uses bars <= t.
    """

    lookback: int = 8
    min_periods: int = 24
    name: str = "logit_momentum_z"

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        p = history_df["close"].astype(float).clip(_P_EPS, 1.0 - _P_EPS)
        logit = np.log(p) - np.log1p(-p)
        # Imputation: the first diff has no predecessor -> 0 (no move observed).
        dl = logit.diff().fillna(0.0)

        momentum = dl.rolling(self.lookback, min_periods=1).sum()
        rms = np.sqrt((dl * dl).expanding(min_periods=self.min_periods).mean())
        # Imputation: during warm-up (< min_periods bars) or in a market that
        # has never moved, the scale is undefined; ffill carries the last valid
        # causal scale forward, then remaining NaN/zero scale -> z = 0.
        rms = rms.where(rms > 0.0).ffill()
        z = momentum / (rms * np.sqrt(self.lookback))
        z = z.fillna(0.0).clip(-_Z_CLIP, _Z_CLIP)

        out = z.reindex(window_df.index).to_numpy(dtype=np.float32)
        assert not np.isnan(out).any(), "logit_momentum_z produced NaN"
        assert out.shape == (len(window_df),), "logit_momentum_z shape mismatch"
        assert np.all(np.abs(out) <= _Z_CLIP), "logit_momentum_z exceeded clip"
        window_df[self.name] = out
        return window_df
