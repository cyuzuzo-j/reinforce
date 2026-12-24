"""Were takers mostly buying or mostly selling YES over the past day?

    out_t = sum_W(net)_t / (sum_W(vol)_t + prior)

``net`` is tokens bought minus tokens sold by takers in a bar, ``vol`` is all tokens
traded. Row t uses bars t-W+1 .. t only. See ``docs/daily_plans/plan_20261224.md``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.base import FeatureTransform
from polymarket_gym.features.registry import register


@dataclass
class TakerImbalance(FeatureTransform):
    """Shrunk share of net taker buying in trailing token volume."""

    window: int = 24
    prior: float = 200.0
    name: str = "taker_imbalance"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        """Full causal series for one market, indexed like ``history_df``."""
        net = history_df["taker_net_tokens"].astype(float)
        vol = history_df["volume_tokens"].astype(float)
        if net.isna().any():
            raise ValueError(f"{self.name}: bars lack the taker side; rebuild the sample")
        # Bars without trades hold 0 net and 0 volume, which is exact, so there is
        # nothing to forward-fill. In warm-up, or after an idle day, the ratio tends to
        # 0 / prior = 0: the intended neutral value, "no evidence of pressure".
        net_sum = net.rolling(window=self.window, min_periods=1).sum()
        vol_sum = vol.rolling(window=self.window, min_periods=1).sum()
        out = net_sum / (vol_sum.clip(lower=0.0) + self.prior)
        assert len(out) == len(history_df), f"{self.name}: length changed"
        assert not out.isna().any(), f"{self.name}: NaN in output"
        assert (out.abs() <= 1.0).all(), f"{self.name}: outside [-1, 1]"
        return out

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        # Rows older than this cannot influence any row of the window.
        tail = history_df.tail(len(window_df) + self.window - 1)
        values = self.compute(tail).reindex(window_df.index).to_numpy(dtype=np.float32)
        assert values.shape == (len(window_df),), f"{self.name}: shape mismatch"
        assert np.isfinite(values).all(), f"{self.name}: non-finite values"
        window_df[self.name] = values
        return window_df


# Register an instance and keep the class importable for tests.
register(TakerImbalance())
