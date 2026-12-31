"""How far is the price above the average entry price of the positions still open?

    out_t = (close_t * open_tokens_t - open_cost_t) / (open_tokens_t + prior)

``open_tokens`` and ``open_cost`` come from ``polymarket_gym.open_positions`` and count every
wallet's position at the end of bar t. Positive means YES holders sit on gains and NO holders
on losses. Row t uses trades up to the end of bar t only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.base import FeatureTransform
from polymarket_gym.features.registry import register


@dataclass
class OpenPositionGain(FeatureTransform):
    """Unrealised gain per open YES token (and loss per open NO token), shrunk to 0."""

    prior: float = 200.0
    name: str = "open_position_gain"
    history_bars: int = 0  # the bar columns already summarise everything since listing

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        """Full causal series for one market, indexed like ``history_df``."""
        held = history_df["open_tokens"].astype(float)
        cost = history_df["open_cost"].astype(float)
        # Positions stay open in idle bars, and the columns already carry them forward within the
        # market. NaN can only mean that the data has no wallets, and hiding that would fake a
        # feature. Before anyone holds a position the ratio is 0 / prior = 0: "no gain or loss".
        if held.isna().any() or cost.isna().any():
            raise ValueError(f"{self.name}: bars lack open positions; rebuild the sample")
        out = (history_df["close"].astype(float) * held - cost) / (held + self.prior)
        assert len(out) == len(history_df), f"{self.name}: length changed"
        assert not out.isna().any(), f"{self.name}: NaN in output"
        assert out.abs().le(1.0).all(), f"{self.name}: outside [-1, 1]"
        return out

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        values = self.compute(history_df.tail(len(window_df))).to_numpy(dtype=np.float32)
        assert values.shape == (len(window_df),), f"{self.name}: shape mismatch"
        assert np.isfinite(values).all(), f"{self.name}: non-finite values"
        window_df[self.name] = values
        return window_df


# Register an instance and keep the class importable for tests.
register(OpenPositionGain())
