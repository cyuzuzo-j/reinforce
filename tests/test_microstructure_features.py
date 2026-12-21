"""Causality and invariant tests for logit-space microstructure features."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from polymarket_gym.features.base import FeatureTransform, apply_features
from polymarket_gym.features.microstructure import (
    AmihudIlliquidityZ,
    LogitVolumeWeightedMomentum,
    logit_returns,
)

# ``@register`` binds the module name to the registered *instance*.
FEATURES = [LogitVolumeWeightedMomentum, AmihudIlliquidityZ]
COLS = [f.name for f in FEATURES]


@pytest.fixture
def history() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 200
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    close = np.clip(0.5 + np.cumsum(rng.normal(0, 0.02, n)), 0.01, 0.99)
    vol = rng.lognormal(5.0, 1.0, n)
    vol[rng.random(n) < 0.2] = 0.0  # empty bars, as produced by build_bars
    return pd.DataFrame({"close": close, "volume_usd": vol}, index=idx)


def _compute(hist: pd.DataFrame, lookback: int | None = None) -> pd.DataFrame:
    window = hist if lookback is None else hist.tail(lookback)
    return apply_features(FEATURES, window, hist)[COLS]


def test_registered_and_protocol_compliant():
    from polymarket_gym.features import available

    names = available()
    for f in FEATURES:
        assert f.name in names
        assert isinstance(f, FeatureTransform)


def test_outputs_finite_and_bounded(history):
    out = _compute(history)
    assert out.shape == (len(history), 2)
    assert np.isfinite(out.to_numpy()).all()
    assert (out.abs() <= 5.0).all().all()
    assert out.iloc[60:].std().gt(0).all(), "features should vary after warm-up"


@pytest.mark.parametrize("t", [0, 5, 23, 24, 25, 60, 120, 198])
def test_prefix_invariance(history, t):
    """Feature at t computed on history[:t+1] equals the full-history value."""
    full = _compute(history)
    prefix = _compute(history.iloc[: t + 1])
    pd.testing.assert_frame_equal(prefix, full.iloc[: t + 1])


@pytest.mark.parametrize("t", [30, 90, 150])
def test_forward_shifted_target_cannot_leak(history, t):
    """Corrupting every bar after t (incl. the target y_t = r_{t+1}) must not
    change any feature value at or before t."""
    rng = np.random.default_rng(t)
    target = logit_returns(history["close"]).shift(-1)
    corrupted = history.copy()
    future = corrupted.index[t + 1 :]
    corrupted.loc[future, "close"] = rng.uniform(0.01, 0.99, len(future))
    corrupted.loc[future, "volume_usd"] = rng.uniform(0, 1e6, len(future))
    new_target = logit_returns(corrupted["close"]).shift(-1)
    assert not np.isclose(target.iloc[t], new_target.iloc[t])  # target changed

    a = _compute(history).iloc[: t + 1]
    b = _compute(corrupted).iloc[: t + 1]
    pd.testing.assert_frame_equal(a, b)


def test_window_slice_matches_full(history):
    """The env passes window=tail(lookback); values must match the full calc."""
    full = _compute(history)
    windowed = _compute(history, lookback=32)
    pd.testing.assert_frame_equal(windowed, full.tail(32))


def test_constant_price_is_neutral():
    idx = pd.date_range("2024-01-01", periods=80, freq="1h", tz="UTC")
    hist = pd.DataFrame({"close": 0.5, "volume_usd": 100.0}, index=idx)
    out = _compute(hist)
    assert (out == 0.0).all().all()


def test_logit_space_symmetry():
    """A move 0.10->0.11 and 0.90->0.89 are equal-magnitude in logit space."""
    up = logit_returns(pd.Series([0.10, 0.11])).iloc[1]
    dn = logit_returns(pd.Series([0.90, 0.89])).iloc[1]
    assert np.isclose(up, -dn)


def test_env_observation_space_grows(in_memory_feed_factory):
    from gymnasium.utils.env_checker import check_env

    from polymarket_gym.config import EnvConfig
    from polymarket_gym.env import PolymarketDirectionalEnv
    from polymarket_gym.spaces import N_WINDOW_FEATURES
    from tests.conftest import make_two_phase_bars

    cfg = EnvConfig(
        bar_size="1h", lookback=8, min_bars_per_episode=24, extra_features=tuple(COLS)
    )
    bars = make_two_phase_bars(120, open_price=0.4, close_price=0.6)
    env = PolymarketDirectionalEnv(config=cfg, feed=in_memory_feed_factory(bars, cfg=cfg))
    assert env.observation_space["window"].shape == (8, N_WINDOW_FEATURES + 2)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    for _ in range(20):
        obs, _, term, trunc, _ = env.step(env.action_space.sample())
        assert np.isfinite(obs["window"]).all()
        if term or trunc:
            break
