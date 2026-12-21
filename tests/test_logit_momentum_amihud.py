"""Leakage and integrity tests for logit-space features."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from polymarket_gym.features.logit_momentum_amihud import (
    AmihudIlliquidityZ,
    LogitMomentumZ,
    logit_returns,
)

# ``@register`` replaces each class with its registered default instance.
FEATURES = [LogitMomentumZ, AmihudIlliquidityZ]


def _random_walk_bars(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    logit = np.cumsum(rng.normal(0.0, 0.08, n))
    close = 1.0 / (1.0 + np.exp(-logit))
    return pd.DataFrame(
        {"close": close, "volume_usd": rng.lognormal(5.0, 1.0, n)}, index=idx
    )


@pytest.fixture
def history() -> pd.DataFrame:
    return _random_walk_bars(300, seed=7)


@pytest.mark.parametrize("feat", FEATURES, ids=lambda f: f.name)
def test_prefix_invariance(feat, history):
    """Value at t computed from history[:t+1] equals value at t from full history."""
    full = feat.compute(history).to_numpy()
    for k in (1, 5, 23, 24, 25, 60, 150, 299):
        prefix = feat.compute(history.iloc[: k + 1]).to_numpy()
        np.testing.assert_allclose(prefix, full[: k + 1], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("feat", FEATURES, ids=lambda f: f.name)
def test_future_perturbation_does_not_change_past(feat, history):
    t = 120
    corrupted = history.copy()
    rng = np.random.default_rng(99)
    start = t + 1
    n_future = len(history) - start
    corrupted.iloc[start:, 0] = rng.uniform(0.01, 0.99, n_future)
    corrupted.iloc[start:, 1] = rng.uniform(0.0, 1e6, n_future)
    a = feat.compute(history).to_numpy()[: t + 1]
    b = feat.compute(corrupted).to_numpy()[: t + 1]
    np.testing.assert_array_equal(a, b)


def _future_return_corr(values: pd.Series, close: pd.Series) -> float:
    fwd = logit_returns(close).shift(-1)  # target shifted forward one bar
    frame = pd.concat([values, fwd], axis=1).dropna().iloc[30:]
    return float(np.corrcoef(frame.iloc[:, 0], frame.iloc[:, 1])[0, 1])


@pytest.mark.parametrize("feat", FEATURES, ids=lambda f: f.name)
def test_shifted_target_shows_no_leakage(feat):
    """On a martingale, a causal feature cannot predict the next return.

    A deliberately leaky control (the feature shifted back one bar) must be
    detected by the same statistic, proving the test has power.
    """
    hist = _random_walk_bars(5000, seed=3)
    values = feat.compute(hist)
    corr = _future_return_corr(values, hist["close"])
    bound = 4.0 / np.sqrt(len(hist))  # ~4 sigma under H0: corr = 0
    assert abs(corr) < bound, f"{feat.name} correlates with future return: {corr:.4f}"

    if feat.name == "logit_momentum_z_20261206":
        # Leaky control contains r_{t+1}/sqrt(L) -> expected corr ~ 1/sqrt(12) ~ 0.29.
        leaky = values.shift(-1)
        leaky_corr = _future_return_corr(leaky, hist["close"])
        assert abs(leaky_corr) > 3 * bound, "leakage control not detected"


@pytest.mark.parametrize("feat", FEATURES, ids=lambda f: f.name)
def test_apply_contract(feat, history):
    window = history.tail(32).copy()
    out = feat.apply(window.copy(), history)
    assert feat.name in out.columns
    assert len(out) == 32
    assert out[feat.name].dtype == np.float32
    assert np.isfinite(out[feat.name]).all()
    assert out[feat.name].abs().max() <= 5.0


@pytest.mark.parametrize("feat", FEATURES, ids=lambda f: f.name)
def test_degenerate_inputs_are_finite(feat):
    idx = pd.date_range("2024-01-01", periods=40, freq="1h", tz="UTC")
    hist = pd.DataFrame({"close": [1.0] * 20 + [0.0] * 20, "volume_usd": 0.0}, index=idx)
    vals = feat.compute(hist)
    assert np.isfinite(vals).all()
    assert len(vals) == 40


def test_warmup_is_neutral(history):
    vals = dataclasses.replace(LogitMomentumZ, min_periods=24).compute(history)
    assert (vals.iloc[:23] == 0.0).all()


def test_registered_and_in_env(in_memory_feed_factory):
    from gymnasium.utils.env_checker import check_env

    from polymarket_gym.config import EnvConfig
    from polymarket_gym.env import PolymarketDirectionalEnv
    from polymarket_gym.features import available
    from polymarket_gym.spaces import N_WINDOW_FEATURES
    from tests.conftest import make_two_phase_bars

    assert {"logit_momentum_z_20261206", "amihud_illiquidity_z"} <= set(available())
    cfg = EnvConfig(
        lookback=8,
        min_bars_per_episode=24,
        extra_features=("logit_momentum_z_20261206", "amihud_illiquidity_z"),
    )
    bars = make_two_phase_bars(120, open_price=0.4, close_price=0.6)
    env = PolymarketDirectionalEnv(config=cfg, feed=in_memory_feed_factory(bars, cfg=cfg))
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs["window"].shape == (8, N_WINDOW_FEATURES + 2)
    obs, *_ = env.step(2)
    assert np.isfinite(obs["window"]).all()
