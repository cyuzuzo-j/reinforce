"""Are the large taker orders on the other side from the small ones?

    T_t   = sum_W(net tokens)_t / sum_W(tokens)_t     direction, weighted by size
    C_t   = sum_W(net trades)_t / sum_W(trades)_t     direction, one vote per trade
    out_t = (T_t - C_t) * n_t / (n_t + prior),        n_t = sum_W(trades)_t

"Net" is taker buys minus taker sells of YES. Positive means the large tickets buy. Row t
uses bars t-W+1 .. t only. See ``docs/daily_plans/plan_20261225.md``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.base import FeatureTransform
from polymarket_gym.features.registry import register


@dataclass
class TakerSizeSkew(FeatureTransform):
    """Size-weighted minus count-weighted taker imbalance over a trailing window."""

    window: int = 24
    prior: float = 10.0
    name: str = "taker_size_skew"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        """Full causal series for one market, indexed like ``history_df``."""
        cols = ["taker_net_tokens", "volume_tokens", "taker_net_trades", "n_trades"]
        bars = history_df[cols].astype(float)
        if bars.isna().any(axis=None):
            raise ValueError(f"{self.name}: bars lack the taker side; rebuild the sample")
        sums = bars.rolling(window=self.window, min_periods=1).sum()
        # Running sums leave rounding residue after large trades. Counts are whole
        # numbers, so rounding them is exact, and a window without trades is known exactly.
        n = sums["n_trades"].round()
        valid = (n > 0) & (sums["volume_tokens"] > 1e-6)
        by_size = (sums["taker_net_tokens"] / sums["volume_tokens"].where(valid)).clip(-1, 1)
        by_count = sums["taker_net_trades"].round() / n.where(valid)
        raw = (by_size - by_count) * n / (n + self.prior)
        # The inputs have no gaps: idle bars hold exact zeros, so there is nothing to
        # forward-fill, and doing so would keep a skew alive after its trades left the
        # window. NaN is left only where the window has no trades. 0 is right there: it
        # means "no evidence that size takes a side".
        out = raw.fillna(0.0)
        assert len(out) == len(history_df), f"{self.name}: length changed"
        assert not out.isna().any(), f"{self.name}: NaN in output"
        assert (out.abs() <= 2.0).all(), f"{self.name}: outside [-2, 2]"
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
register(TakerSizeSkew())
