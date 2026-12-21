"""Causality and integrity tests for log-odds features.

The three leakage tests:
  1. prefix invariance  - value at t is identical whether or not future rows exist.
  2. future perturbation - scrambling rows after t never changes values <= t.
  3. shifted target      - on an i.i.d. log-odds random walk the feature has ~0
     correlation with the *next* bar's move, while a deliberately leaky control
     built with shift(-1) correlates strongly (so the test can tell them apart).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from polymarket_gym.config import EnvConfig
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.features.logit_space import (
    LogitEfficiencyRatio,
    LogitMomentumZ,
    logit_close,
)
from polymarket_gym.spaces import N_WINDOW_FEATURES
from tests.conftest import make_two_phase_bars

HONEST_CORR_MAX = 0.05  # |corr| bound for a causal feature vs next-bar move
LEAKY_CORR_MIN = 0.15  # the shift(-1) control must exceed this to prove power

# `@register` replaces each class name with its registered (default) instance.
FEATURES = [LogitMomentumZ, LogitEfficiencyRatio]


def _random_walk_df(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    logit = np.cumsum(rng.normal(0.0, 0.1, n))
    close = 1.0 / (1.0 + np.exp(-logit))
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"close": close}, index=idx)


@pytest.mark.parametrize("feat", FEATURES, ids=lambda f: f.name)
def test_prefix_invariance(feat):
    df = _random_walk_df(200, seed=1)
    full = feat.compute(df).to_numpy()
    prefix = np.array([feat.compute(df.iloc[: t + 1]).iloc[-1] for t in range(len(df))])
    np.testing.assert_allclose(prefix, full, rtol=0, atol=1e-12)


@pytest.mark.parametrize("feat", FEATURES, ids=lambda f: f.name)
def test_future_perturbation_does_not_change_past(feat):
    df = _random_walk_df(200, seed=2)
    cut = 120
    perturbed = df.copy()
    rng = np.random.default_rng(99)
    perturbed.iloc[cut:, 0] = rng.uniform(0.01, 0.99, len(df) - cut)
    a = feat.compute(df).iloc[:cut]
    b = feat.compute(perturbed).iloc[:cut]
    pd.testing.assert_series_equal(a, b)


@pytest.mark.parametrize("feat", FEATURES, ids=lambda f: f.name)
def test_shifted_target_shows_no_leakage(feat):
    df = _random_walk_df(5000, seed=3)
    fwd_move = logit_close(df).diff().shift(-1)  # target: next bar's log-odds move
    honest = feat.compute(df)
    leaky = feat.compute(df).shift(-1)  # control: peeks one bar ahead
    mask = fwd_move.notna() & leaky.notna()
    corr_honest = np.corrcoef(honest[mask], fwd_move[mask])[0, 1]
    corr_leaky = np.corrcoef(leaky[mask], fwd_move[mask])[0, 1]
    assert abs(corr_honest) < HONEST_CORR_MAX, f"honest corr={corr_honest:.4f}"
    assert corr_leaky > LEAKY_CORR_MIN, f"leak control too weak: {corr_leaky:.4f}"


@pytest.mark.parametrize("feat", FEATURES, ids=lambda f: f.name)
def test_apply_contract_and_imputation(feat):
    df = _random_walk_df(40, seed=4)
    df.iloc[:20, 0] = 0.5  # flat warm-up -> undefined stats -> must impute to 0
    window = df.tail(10).copy()
    out = feat.apply(window.copy(), df)
    assert out.shape == (10, 2)
    assert not out[feat.name].isnull().any()
    assert feat.compute(df).iloc[:8].eq(0.0).all()


def test_efficiency_ratio_extremes():
    idx = pd.date_range("2024-01-01", periods=40, freq="1h", tz="UTC")
    up = pd.DataFrame({"close": np.linspace(0.2, 0.8, 40)}, index=idx)
    down = pd.DataFrame({"close": np.linspace(0.8, 0.2, 40)}, index=idx)
    er = LogitEfficiencyRatio
    assert er.compute(up).iloc[-1] == pytest.approx(1.0)
    assert er.compute(down).iloc[-1] == pytest.approx(-1.0)


def test_logit_features_in_env(in_memory_feed_factory):
    cfg = EnvConfig(
        bar_size="1h",
        lookback=8,
        min_bars_per_episode=24,
        extra_features=("logit_momentum_z_20261215", "logit_efficiency_ratio"),
    )
    bars = make_two_phase_bars(120, open_price=0.4, close_price=0.6)
    feed = in_memory_feed_factory(bars, cfg=cfg)
    env = PolymarketDirectionalEnv(config=cfg, feed=feed)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs["window"].shape == (8, N_WINDOW_FEATURES + 2)
    obs, *_ = env.step(0)
    assert np.isfinite(obs["window"]).all()
