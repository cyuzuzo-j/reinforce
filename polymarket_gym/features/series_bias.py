"""Price change due if this market is mispriced like earlier events of its question series.

    out_t = listing_bias * close_t * (1 - close_t)

``listing_bias`` comes from ``polymarket_gym.series_bias`` and is fixed when the market is created.
It is roughly the log-odds shift that would have corrected the earlier prices. Positive means
YES used to be too cheap. Row t uses the close of bar t and nothing later.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.base import FeatureTransform
from polymarket_gym.features.registry import register


@dataclass
class SeriesBias(FeatureTransform):
    """Pricing bias of earlier events in the series, converted to a price change."""

    name: str = "series_bias"
    history_bars: int = 0  # only the current bar is read

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        """Full causal series for one market, indexed like ``history_df``."""
        # The bias is constant per market and never missing in a sample that has it. NaN means
        # that the sample was built without series data. Filling it would fake "no bias" (0).
        bias = history_df["listing_bias"].astype(float)
        if bias.isna().any():
            raise ValueError(f"{self.name}: bars lack a series bias; rebuild the sample")
        close = history_df["close"].astype(float)
        out = bias * close * (1.0 - close)
        assert len(out) == len(history_df), f"{self.name}: length changed"
        assert not out.isna().any(), f"{self.name}: NaN in output"
        return out

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        values = self.compute(history_df.tail(len(window_df))).to_numpy(dtype=np.float32)
        assert values.shape == (len(window_df),), f"{self.name}: shape mismatch"
        assert np.isfinite(values).all(), f"{self.name}: non-finite values"
        window_df[self.name] = values
        return window_df


# Register an instance and keep the class importable for tests.
register(SeriesBias())
