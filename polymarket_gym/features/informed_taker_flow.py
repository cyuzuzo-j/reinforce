"""Which side do the takers with a profitable record trade?

    out_t = sum_W(skilled_net_tokens)_t / (sum_W(volume_tokens)_t + prior)

``skilled_net_tokens`` is net taker buying by wallets whose trades in *other* markets made money
in the two months before this one was created, see ``polymarket_gym.wallet_skill``. Positive
means they buy YES. Row t uses bars t-W+1 .. t only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.base import FeatureTransform
from polymarket_gym.features.registry import register


@dataclass
class InformedTakerFlow(FeatureTransform):
    """Shrunk share of trailing volume that is net flow of wallets with a good record."""

    window: int = 24
    prior: float = 200.0
    name: str = "informed_taker_flow"

    @property
    def history_bars(self) -> int:
        """Bars before the observation window that can influence it."""
        return self.window - 1

    def compute(self, history_df: pd.DataFrame, column: str = "skilled_net_tokens") -> pd.Series:
        """Full causal series for one market, indexed like ``history_df``."""
        net = history_df[column].astype(float)
        volume = history_df["volume_tokens"].astype(float)
        # The columns have no gaps: idle bars hold exact zeros, so there is nothing to forward
        # fill. NaN can only mean that the data has no wallet records, and hiding that would
        # fake a feature. In warm-up and idle windows the ratio is 0 / prior = 0, which is the
        # right neutral value: "no evidence of skilled flow".
        if net.isna().any():
            raise ValueError(f"{self.name}: bars lack the taker records; rebuild the sample")
        flow = net.rolling(window=self.window, min_periods=1).sum()
        total = volume.rolling(window=self.window, min_periods=1).sum().clip(lower=0.0)
        out = flow / (total + self.prior)
        assert len(out) == len(history_df), f"{self.name}: length changed"
        assert not out.isna().any(), f"{self.name}: NaN in output"
        assert out.abs().le(1.0).all(), f"{self.name}: outside [-1, 1]"
        return out

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        tail = history_df.tail(len(window_df) + self.history_bars)
        values = self.compute(tail).tail(len(window_df)).to_numpy(dtype=np.float32)
        assert values.shape == (len(window_df),), f"{self.name}: shape mismatch"
        assert np.isfinite(values).all(), f"{self.name}: non-finite values"
        window_df[self.name] = values
        return window_df


# Register an instance and keep the class importable for tests.
register(InformedTakerFlow())
