"""Implied bars-to-resolution from the martingale variance identity.

For a martingale price p settling at Y in {0, 1}, the expected sum of all future
squared increments equals ``p (1 - p)``. Dividing that by the recent quadratic
variation per bar gives the number of bars the market is "pricing in" before it
resolves. See ``docs/daily_plans/plan_20261222.md``.

    d_t   = p_t - p_{t-1}
    raw_t = rollmean_W(d_t^2)
    qv_t  = max(raw_t + 2 rollmean_W(d_t d_{t-1}), 0.1 raw_t, tick^2 / W)
    out_t = clip(ln(p_t (1 - p_t) / qv_t / W) / 2, -5, 5)

Only trailing ``.rolling(W)`` statistics are used, so bar t depends on bars <= t.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from polymarket_gym.features.registry import register

_MIN_QV_FRACTION = 0.1


def quadratic_variation(
    price: pd.Series, window: int, min_periods: int, correct_bounce: bool = True
) -> pd.Series:
    """Trailing per-bar quadratic variation, optionally net of bid-ask bounce.

    Print noise e inflates E[d^2] by 2 Var(e) and gives d a lag-1 autocovariance
    of -Var(e), so adding twice the autocovariance removes it.
    """
    d = price.diff()
    raw = (d**2).rolling(window=window, min_periods=min_periods).mean()
    if not correct_bounce:
        return raw
    # Second moments about zero, not about the sample mean: a martingale
    # increment has mean zero, so no location estimate is needed.
    autocov = (d * d.shift(1)).rolling(window=window, min_periods=min_periods).mean()
    # Imputation: the lagged product becomes available one bar after raw does.
    # On that single warm-up bar no correction is applied.
    corrected = raw + 2.0 * autocov.fillna(0.0)
    # The corrected estimator can go negative in small samples; keep a fraction of raw.
    return corrected.clip(lower=_MIN_QV_FRACTION * raw)


@dataclass
class ImpliedResolutionClock:
    """Scaled log of implied bars to resolution. Low = resolving fast, high = idle.

    Symmetric under p -> 1 - p and deliberately non-directional.
    """

    window: int = 32
    min_periods: int = 8
    tick: float = 1e-3
    clip: float = 5.0
    correct_bounce: bool = True
    name: str = "implied_resolution_clock"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        """Causal series indexed like ``history_df``."""
        # Imputation: a missing close means "no new trade", so carry the last one.
        price = history_df["close"].astype(float).ffill()
        price = price.clip(lower=self.tick, upper=1.0 - self.tick)
        qv = quadratic_variation(price, self.window, self.min_periods, self.correct_bounce)
        # An idle window is real information (nothing is resolving), so it hits
        # this floor of one tick move per window instead of being treated as NaN.
        qv = qv.clip(lower=self.tick**2 / self.window)
        implied_bars = price * (1.0 - price) / qv
        out = np.log(implied_bars / self.window) / 2.0
        # Imputation: remaining NaNs are the warm-up prefix. Forward-fill cannot
        # reach them, so they become 0 (implied horizon equal to one window).
        out = out.ffill().fillna(0.0).clip(lower=-self.clip, upper=self.clip)
        out = out.astype(np.float32)
        assert len(out) == len(history_df), f"{self.name}: length drift"
        assert not out.isnull().any(), f"{self.name}: NaN after imputation"
        return out

    def apply(self, window_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        # The last n values need n + W + 1 closes, so per-step cost stays constant
        # as the episode grows.
        needed = len(window_df) + self.window + 1
        values = self.compute(history_df.tail(needed)).tail(len(window_df))
        assert values.index.equals(window_df.index), f"{self.name}: window misaligned"
        assert np.isfinite(values.to_numpy()).all(), f"{self.name}: non-finite output"
        window_df[self.name] = values
        return window_df


# ``register`` replaces a decorated class with its instance. Registering an
# instance explicitly keeps the class importable for tests and ablations.
register(ImpliedResolutionClock())
