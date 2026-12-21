"""Leakage, imputation and integration tests for ``logit_flow_z``."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from polymarket_gym.features.logit_flow_20261211 import (
    LogitVolumeFlowZ,
    expanding_zscore,
    logit_increments,
)

N_BARS = 200


def _random_history(seed: int = 7, n: int = N_BARS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    logit = np.cumsum(rng.normal(0.0, 0.08, n))
    close = 1.0 / (1.0 + np.exp(-logit))
    vol = rng.lognormal(5.0, 1.0, n)
    vol[rng.random(n) < 0.15] = 0.0  # empty bars, as build_bars emits them
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume_usd": vol},
        index=idx,
    )


def _feature() -> LogitVolumeFlowZ:
    return LogitVolumeFlowZ()


def test_prefix_invariance_every_t():
    """Row t computed on history[:t+1] equals row t computed on the full history."""
    hist = _random_history()
    feat = _feature()
    full = feat.compute(hist).to_numpy()
    prefix = np.array([feat.compute(hist.iloc[: t + 1]).iloc[-1] for t in range(len(hist))])
    np.testing.assert_allclose(prefix, full, rtol=0, atol=1e-12)


def _leaky_control(hist: pd.DataFrame) -> pd.Series:
    """Deliberately leaky reference: peeks at the next bar's logit move."""
    return logit_increments(hist["close"], 1e-4).shift(-1).fillna(0.0)


@pytest.mark.parametrize("t", [30, 80, 150])
def test_forward_shifted_target_cannot_leak(t):
    """Perturbing bars > t changes target y_t = dlogit_{t+1} but not features <= t."""
    hist = _random_history()
    target = logit_increments(hist["close"], 1e-4).shift(-1)
    perturbed = hist.copy()
    rng = np.random.default_rng(t)
    perturbed.iloc[t + 1 :, perturbed.columns.get_loc("close")] = rng.uniform(
        0.01, 0.99, len(hist) - t - 1
    )
    perturbed.iloc[t + 1 :, perturbed.columns.get_loc("volume_usd")] *= 50.0
    target_p = logit_increments(perturbed["close"], 1e-4).shift(-1)
    assert abs(target.iloc[t] - target_p.iloc[t]) > 1e-6, "perturbation must move y_t"

    feat = _feature()
    a = feat.compute(hist).iloc[: t + 1].to_numpy()
    b = feat.compute(perturbed).iloc[: t + 1].to_numpy()
    np.testing.assert_array_equal(a, b)

    # Sanity: the same check flags a leaky control, so the test has power.
    leak_a = _leaky_control(hist).iloc[: t + 1].to_numpy()
    leak_b = _leaky_control(perturbed).iloc[: t + 1].to_numpy()
    assert not np.array_equal(leak_a, leak_b)


def test_no_correlation_with_future_target_beyond_noise():
    """On a driftless random walk, |corr(z_t, y_{t+1})| is at noise level."""
    hist = _random_history(seed=11, n=4000)
    z = _feature().compute(hist)
    y = logit_increments(hist["close"], 1e-4).shift(-1)
    corr = pd.concat([z, y], axis=1).dropna().corr().iloc[0, 1]
    leak_corr = pd.concat([_leaky_control(hist), y], axis=1).dropna().corr().iloc[0, 1]
    assert abs(corr) < 4.0 / np.sqrt(len(hist))
    assert leak_corr > 0.99


def test_no_nan_and_clip_bounds():
    hist = _random_history()
    z = _feature().compute(hist)
    assert not z.isnull().any()
    assert z.abs().max() <= 5.0
    assert (z.iloc[:23] == 0.0).all(), "warm-up rows must be zero-imputed"


def test_constant_series_imputes_to_zero():
    z = expanding_zscore(pd.Series(np.zeros(50)), min_periods=5, clip=5.0)
    assert not z.isnull().any()
    assert (z == 0.0).all()


def test_extreme_prices_are_finite():
    hist = _random_history()
    hist["close"] = np.where(np.arange(len(hist)) % 2 == 0, 0.0, 1.0)
    z = _feature().compute(hist)
    assert np.isfinite(z.to_numpy()).all()


def test_apply_window_slice_matches_history_tail():
    hist = _random_history()
    window = hist.tail(32).copy()
    out = _feature().apply(window.copy(), hist)
    assert out.shape == (32, hist.shape[1] + 1)
    np.testing.assert_allclose(
        out["logit_flow_z"].to_numpy(),
        _feature().compute(hist).tail(32).to_numpy(dtype=np.float32),
    )


def test_env_observation_space_and_step(in_memory_feed_factory):
    from gymnasium.utils.env_checker import check_env

    from polymarket_gym.config import EnvConfig
    from polymarket_gym.env import PolymarketDirectionalEnv
    from polymarket_gym.spaces import N_WINDOW_FEATURES
    from tests.conftest import make_two_phase_bars

    cfg = EnvConfig(
        bar_size="1h", lookback=8, min_bars_per_episode=24, extra_features=("logit_flow_z",)
    )
    bars = make_two_phase_bars(120, open_price=0.4, close_price=0.6)
    env = PolymarketDirectionalEnv(config=cfg, feed=in_memory_feed_factory(bars, cfg=cfg))
    assert env.observation_space["window"].shape == (8, N_WINDOW_FEATURES + 1)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    for _ in range(20):
        obs, *_ = env.step(1)
        assert env.observation_space.contains(obs)
        assert np.isfinite(obs["window"]).all()
