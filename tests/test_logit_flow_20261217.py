"""Correctness and look-ahead-bias tests for ``polymarket_gym.features.logit_flow_20261217``."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from polymarket_gym.features.logit_flow_20261217 import (
    LogitVWAPGap,
    VolumeConfirmedLogitMomentum,
    expanding_zscore,
    logit,
)

# `@register` replaces each class with its registered default instance.
FEATURES = [LogitVWAPGap, VolumeConfirmedLogitMomentum]


def _random_walk_bars(n: int, seed: int) -> pd.DataFrame:
    """Logit-space random walk: no predictable component by construction."""
    rng = np.random.default_rng(seed)
    lo = np.cumsum(rng.normal(0.0, 0.05, n))
    close = 1.0 / (1.0 + np.exp(-lo))
    tok = rng.uniform(10.0, 1000.0, n) * (rng.random(n) > 0.1)
    usd = tok * np.clip(close + rng.normal(0.0, 0.005, n), 1e-3, 1 - 1e-3)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close,
         "volume_usd": usd, "volume_tokens": tok, "n_trades": (tok > 0).astype(int),
         "hl_range": 0.0, "rv": 0.0},
        index=idx,
    )


def _full_series(feature, hist: pd.DataFrame) -> pd.Series:
    out = feature.apply(hist.copy(), hist)
    return out[feature.name]


@pytest.mark.parametrize("feature", FEATURES, ids=lambda f: f.name)
def test_prefix_invariance(feature):
    """Value at t from history[:t+1] must equal value at t from full history."""
    hist = _random_walk_bars(300, seed=1)
    full = _full_series(feature, hist)
    for t in (5, 40, 150, 299):
        prefix = hist.iloc[: t + 1]
        val = feature.apply(prefix.tail(1).copy(), prefix)[feature.name].iloc[-1]
        assert val == pytest.approx(full.iloc[t], abs=1e-6)


@pytest.mark.parametrize("feature", FEATURES, ids=lambda f: f.name)
def test_future_garbage_does_not_change_past(feature):
    """Replacing every bar after t with adversarial values leaves [0..t] unchanged."""
    hist = _random_walk_bars(200, seed=2)
    poisoned = hist.copy()
    t = 120
    poisoned.iloc[t + 1:, poisoned.columns.get_loc("close")] = 0.999
    poisoned.iloc[t + 1:, poisoned.columns.get_loc("volume_usd")] = 1e9
    a = _full_series(feature, hist).iloc[: t + 1]
    b = _full_series(feature, poisoned).iloc[: t + 1]
    pd.testing.assert_series_equal(a, b)


@pytest.mark.parametrize("feature", FEATURES, ids=lambda f: f.name)
def test_shifted_target_has_no_leakage(feature):
    """Feature_t vs ret_{t+1} on a random walk must be uncorrelated.

    A deliberately leaky control built from ret_{t+1} must correlate strongly,
    proving the test has power to detect leakage.
    """
    hist = _random_walk_bars(20_000, seed=3)
    feat = _full_series(feature, hist)
    fwd_ret = logit(hist["close"]).diff().shift(-1)  # target shifted forward
    mask = fwd_ret.notna()
    rho = np.corrcoef(feat[mask], fwd_ret[mask])[0, 1]
    assert abs(rho) < 0.05, f"{feature.name} correlates with future return: {rho:.3f}"

    leaky = expanding_zscore(fwd_ret.fillna(0.0), 8)
    rho_leak = np.corrcoef(leaky[mask], fwd_ret[mask])[0, 1]
    assert rho_leak > 0.5, "control failed: test lacks power to detect leakage"


@pytest.mark.parametrize("feature", FEATURES, ids=lambda f: f.name)
def test_output_finite_and_bounded(feature):
    hist = _random_walk_bars(500, seed=4)
    hist.iloc[:50, hist.columns.get_loc("volume_tokens")] = 0.0  # no-trade warm-up
    hist.iloc[:50, hist.columns.get_loc("volume_usd")] = 0.0
    window = hist.tail(32).copy()
    out = feature.apply(window, hist)
    vals = out[feature.name].to_numpy()
    assert vals.shape == (32,)
    assert np.isfinite(vals).all()
    assert (np.abs(vals) <= 5.0).all()


def test_flat_market_is_neutral():
    hist = _random_walk_bars(100, seed=5)
    hist["close"] = 0.5
    hist["volume_usd"] = 0.5 * hist["volume_tokens"]  # every trade at the mark
    for feature in FEATURES:
        vals = _full_series(feature, hist).to_numpy()
        assert np.allclose(vals, 0.0), feature.name


def test_expanding_zscore_uses_no_global_stats():
    x = pd.Series(np.arange(20, dtype=float))
    z = expanding_zscore(x, min_periods=3)
    assert (z.iloc[:2] == 0.0).all()  # warm-up imputed to neutral
    # Monotone ramp: each point is above its running mean, so z > 0 (a global
    # z-score would instead be negative for the first half).
    assert (z.iloc[2:] > 0.0).all()
