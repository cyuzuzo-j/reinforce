"""Tests for ``implied_resolution_clock``: correctness, look-ahead safety, env API."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from polymarket_gym.features import available, get
from polymarket_gym.features.implied_resolution_clock import (
    ImpliedResolutionClock,
    quadratic_variation,
)

NAME = "implied_resolution_clock"


def _bars(n: int = 300, seed: int = 3, sd: float = 0.01) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = np.clip(0.5 + np.cumsum(rng.normal(0, sd, n)), 0.05, 0.95)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"close": close}, index=idx)


def _feature(hist: pd.DataFrame) -> pd.Series:
    return ImpliedResolutionClock().compute(hist)


def test_registered_and_column_name():
    assert NAME in available()
    hist = _bars()
    out = get(NAME).apply(hist.tail(32).copy(), hist)[NAME]
    assert out.shape == (32,)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    assert (out.abs() <= 5.0).all()


@pytest.mark.parametrize("t", [0, 5, 8, 9, 40, 120, 299])
def test_truncation_invariance(t):
    hist = _bars()
    truncated = _feature(hist.iloc[: t + 1]).iloc[-1]
    assert truncated == pytest.approx(_feature(hist).iloc[t], abs=1e-5)


@pytest.mark.parametrize("n", [32, 40, 65, 66, 300])
def test_bounded_tail_matches_full_history(n):
    hist = _bars(n)
    out = ImpliedResolutionClock().apply(hist.tail(32).copy(), hist)[NAME]
    np.testing.assert_allclose(out, _feature(hist).tail(32), atol=1e-5)


def test_future_shock_does_not_leak():
    hist = _bars()
    shocked = hist.copy()
    shocked.iloc[150:] = 0.99
    base, after = _feature(hist), _feature(shocked)
    pd.testing.assert_series_equal(base.iloc[:150], after.iloc[:150])
    assert not base.iloc[150:].equals(after.iloc[150:])


@pytest.mark.parametrize("shift", [1, 5, 24])
def test_forward_shifted_target_proves_no_leak(shift):
    """The feature must not see, or correlate with, a martingale's future return.

    The positive control replaces the close with its future value and checks
    that the same comparison does detect a real leak.
    """
    hist = _bars(4000, sd=0.002)
    target = hist["close"].shift(-shift) - hist["close"]
    base = _feature(hist)
    pd.testing.assert_series_equal(base, _feature(hist.assign(target=target)))
    assert abs(base.iloc[32:-shift].corr(target.iloc[32:-shift])) < 0.15
    leaky = _feature(hist.assign(close=hist["close"].shift(-shift).ffill()))
    assert not np.allclose(base.iloc[32:-shift], leaky.iloc[32:-shift], atol=1e-5)


def test_yes_no_symmetry():
    hist = _bars()
    np.testing.assert_allclose(_feature(hist), _feature(1.0 - hist), atol=1e-4)


def test_recovers_known_horizon():
    """p = 0.5 with +-1c steps has p(1-p)/qv = 0.25 / 0.0001 = 2500 bars."""
    rng = np.random.default_rng(0)
    price = pd.Series(0.5 + 0.01 * np.cumsum(rng.choice([-1.0, 1.0], 20_000)))
    qv = quadratic_variation(price, window=20_000, min_periods=8).iloc[-1]
    assert 0.25 / qv == pytest.approx(2500, rel=0.05)


def test_bounce_correction_removes_print_noise():
    rng = np.random.default_rng(1)
    n = 50_000
    latent = np.cumsum(rng.normal(0, 0.01, n))
    price = pd.Series(latent + rng.normal(0, 0.01, n))
    naive = quadratic_variation(price, n, 8, correct_bounce=False).iloc[-1]
    corrected = quadratic_variation(price, n, 8).iloc[-1]
    assert naive == pytest.approx(3e-4, rel=0.05)
    assert corrected == pytest.approx(1e-4, rel=0.1)


def test_imputation_policy():
    out = _feature(_bars())
    assert (out.iloc[:8] == 0.0).all()  # warm-up
    idle = _bars()
    idle["close"] = 0.4
    assert (_feature(idle).iloc[8:] > 4.0).all()  # idle: far from resolution
    gappy = _bars()
    gappy.iloc[100:110] = np.nan
    assert np.isfinite(_feature(gappy)).all()


def test_faster_market_reads_nearer_resolution():
    assert _feature(_bars(sd=0.02)).iloc[50:].mean() < _feature(_bars(sd=0.002)).iloc[50:].mean()


def test_env_reset_step_shapes(in_memory_feed_factory):
    from gymnasium.utils.env_checker import check_env

    from polymarket_gym.config import EnvConfig
    from polymarket_gym.env import PolymarketDirectionalEnv
    from polymarket_gym.spaces import N_WINDOW_FEATURES
    from tests.conftest import make_two_phase_bars

    cfg = EnvConfig(lookback=8, min_bars_per_episode=24, extra_features=(NAME,))
    bars = make_two_phase_bars(120, open_price=0.4, close_price=0.6)
    env = PolymarketDirectionalEnv(config=cfg, feed=in_memory_feed_factory(bars, cfg=cfg))
    assert env.observation_space["window"].shape == (8, N_WINDOW_FEATURES + 1)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    obs, *_ = env.step(2)
    assert env.observation_space.contains(obs)
