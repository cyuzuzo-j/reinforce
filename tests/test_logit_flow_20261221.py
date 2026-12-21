"""Leakage and correctness tests for ``polymarket_gym.features.logit_flow_20261221``."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from polymarket_gym.features.base import apply_features
from polymarket_gym.features.logit_flow_20261221 import (
    LogitVWAPDeviation,
    SignedFlowImbalance,
    _logit,
)

# ``@register`` returns the registered *instance*, so these names are instances;
# use ``dataclasses.replace`` to vary hyper-parameters.
FEATURES = [LogitVWAPDeviation, SignedFlowImbalance]
IDS = [f.name for f in FEATURES]


@pytest.fixture
def history() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 300
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    close = np.clip(0.3 + np.cumsum(rng.normal(0, 0.02, n)), 0.01, 0.99)
    vol = rng.uniform(0, 1000, n)
    vol[40:70] = 0.0  # a dead stretch exercises the zero-denominator path
    return pd.DataFrame({"close": close, "volume_usd": vol}, index=idx)


def _full(feature, hist: pd.DataFrame) -> pd.Series:
    out = apply_features([feature], hist, hist)
    return out[feature.name]


@pytest.mark.parametrize("feature", FEATURES, ids=IDS)
def test_prefix_invariance(feature, history):
    """f(history[:t+1])[t] == f(history)[t] for every t — the causal-process definition."""
    full = _full(feature, history).to_numpy()
    prefix_vals = np.array(
        [_full(feature, history.iloc[: t + 1]).iloc[-1] for t in range(len(history))]
    )
    np.testing.assert_array_equal(prefix_vals, full)


@pytest.mark.parametrize("feature", FEATURES, ids=IDS)
def test_future_perturbation_does_not_move_past(feature, history):
    cut = 150
    perturbed = history.copy()
    rng = np.random.default_rng(99)
    perturbed.iloc[cut:, 0] = rng.uniform(0.01, 0.99, len(history) - cut)
    perturbed.iloc[cut:, 1] = rng.uniform(0, 1e5, len(history) - cut)
    a = _full(feature, history).iloc[:cut]
    b = _full(feature, perturbed).iloc[:cut]
    pd.testing.assert_series_equal(a, b)


@pytest.mark.parametrize("feature", FEATURES, ids=IDS)
def test_shifted_target_is_not_encoded(feature, history):
    """Target y_t = logit return t->t+1 (shift(-1)). Appending it must not change f,
    and f must not reproduce y (which would imply it already sees t+1)."""
    y = _logit(history["close"]).diff().shift(-1)
    leaky = history.assign(target=y)
    base = _full(feature, history)
    with_target = _full(feature, leaky)
    pd.testing.assert_series_equal(base, with_target)

    mask = y.notna() & (y.abs() > 1e-9)
    corr_future = np.corrcoef(base[mask], y[mask])[0, 1]
    assert abs(corr_future) < 0.5, f"suspicious contemporaneous fit with future target: {corr_future}"
    assert not np.allclose(base[mask].to_numpy(), y[mask].to_numpy())


@pytest.mark.parametrize("feature", FEATURES, ids=IDS)
def test_window_slice_matches_history(feature, history):
    window = history.tail(32)
    out = apply_features([feature], window, history)
    expected = _full(feature, history).tail(32)
    np.testing.assert_array_equal(out[feature.name].to_numpy(), expected.to_numpy())
    assert out[feature.name].dtype == np.float32


def test_flow_imbalance_signs():
    idx = pd.date_range("2024-01-01", periods=20, freq="1h", tz="UTC")
    up = pd.DataFrame({"close": np.linspace(0.2, 0.8, 20), "volume_usd": 10.0}, index=idx)
    fi = _full(replace(SignedFlowImbalance, window=5), up)
    assert (fi.iloc[5:] == 1.0).all()
    down = up.assign(close=up["close"].to_numpy()[::-1])
    assert (_full(replace(SignedFlowImbalance, window=5), down).iloc[5:] == -1.0).all()


def test_zero_volume_is_imputed_not_nan(history):
    for feature in FEATURES:
        assert _full(feature, history).notna().all()
    # Bars 40..69 have zero volume; once the 12-bar window is fully dead (t >= 52)
    # the denominator is 0 and the ffill policy must carry FI[51] forward.
    fi = _full(SignedFlowImbalance, history)
    assert (fi.iloc[52:70] == fi.iloc[51]).all()


def test_env_observation_with_new_features(in_memory_feed_factory):
    from gymnasium.utils.env_checker import check_env

    from polymarket_gym.config import EnvConfig
    from polymarket_gym.env import PolymarketDirectionalEnv
    from polymarket_gym.spaces import N_WINDOW_FEATURES
    from tests.conftest import make_two_phase_bars

    cfg = EnvConfig(lookback=8, min_bars_per_episode=24, extra_features=tuple(IDS))
    env = PolymarketDirectionalEnv(
        config=cfg, feed=in_memory_feed_factory(make_two_phase_bars(60, open_price=0.4, close_price=0.6), cfg=cfg)
    )
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs["window"].shape == (8, N_WINDOW_FEATURES + 2)
    obs, *_ = env.step(2)
    assert env.observation_space.contains(obs)


def test_logit_vwap_z_symmetry():
    idx = pd.date_range("2024-01-01", periods=60, freq="1h", tz="UTC")
    rng = np.random.default_rng(3)
    p = np.clip(0.5 + np.cumsum(rng.normal(0, 0.02, 60)), 0.05, 0.95)
    vol = rng.uniform(1, 100, 60)
    a = _full(LogitVWAPDeviation, pd.DataFrame({"close": p, "volume_usd": vol}, index=idx))
    b = _full(LogitVWAPDeviation, pd.DataFrame({"close": 1 - p, "volume_usd": vol}, index=idx))
    np.testing.assert_allclose(a.to_numpy(), -b.to_numpy(), atol=1e-5)
