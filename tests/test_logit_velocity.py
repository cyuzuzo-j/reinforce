from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from polymarket_gym.features.logit_velocity import causal_logit_velocity_z


def _logit_random_walk(n: int, seed: int, step: float = 0.08) -> pd.Series:
    rng = np.random.default_rng(seed)
    logit = np.cumsum(rng.normal(0.0, step, n))
    p = 1.0 / (1.0 + np.exp(-logit))
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.Series(p, index=idx, name="close")


def _logit(p: pd.Series) -> pd.Series:
    q = p.clip(1e-4, 1 - 1e-4)
    return np.log(q / (1 - q))


def test_no_nans_and_bounded():
    closes = _logit_random_walk(500, seed=1)
    z = causal_logit_velocity_z(closes)
    assert len(z) == len(closes)
    assert not z.isnull().any()
    assert float(z.abs().max()) <= 5.0


@pytest.mark.parametrize("t", [0, 3, 7, 30, 200, 499])
def test_prefix_invariance(t):
    closes = _logit_random_walk(500, seed=2)
    full = causal_logit_velocity_z(closes)
    prefix = causal_logit_velocity_z(closes.iloc[: t + 1])
    np.testing.assert_array_equal(full.iloc[: t + 1].to_numpy(), prefix.to_numpy())


def test_future_perturbation_does_not_change_past():
    closes = _logit_random_walk(400, seed=3)
    t = 250
    garbage = closes.copy()
    rng = np.random.default_rng(99)
    garbage.iloc[t + 1 :] = rng.uniform(0.01, 0.99, len(closes) - t - 1)
    a = causal_logit_velocity_z(closes).iloc[: t + 1]
    b = causal_logit_velocity_z(garbage).iloc[: t + 1]
    np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())


def test_shifted_target_has_no_correlation_but_leaky_control_does():
    """Shift the target forward: on an i.i.d. log-odds walk the next increment
    is independent of the past, so a causal feature must be uncorrelated with
    it. A feature built from shift(-1) data (deliberate leakage) must not be."""
    closes = _logit_random_walk(20_000, seed=4)
    target = _logit(closes).diff().shift(-1)  # forward one-bar log-odds return
    z = causal_logit_velocity_z(closes)
    mask = target.notna()
    causal_corr = float(np.corrcoef(z[mask], target[mask])[0, 1])
    assert abs(causal_corr) < 0.03, causal_corr

    leaky = causal_logit_velocity_z(closes.shift(-1).ffill())
    leaky_corr = float(np.corrcoef(leaky[mask], target[mask])[0, 1])
    assert leaky_corr > 0.25, leaky_corr


def test_sign_tracks_trend():
    idx = pd.date_range("2024-01-01", periods=100, freq="1h", tz="UTC")
    rng = np.random.default_rng(5)
    up = 1 / (1 + np.exp(-(np.linspace(-1, 1, 100) + rng.normal(0, 0.01, 100))))
    z = causal_logit_velocity_z(pd.Series(up, index=idx))
    assert float(z.iloc[60:].mean()) > 1.0
    z_down = causal_logit_velocity_z(pd.Series(1 - up, index=idx))
    assert float(z_down.iloc[60:].mean()) < -1.0


def test_registered_and_in_env(in_memory_feed_factory):
    from gymnasium.utils.env_checker import check_env

    from polymarket_gym import features
    from polymarket_gym.config import EnvConfig
    from polymarket_gym.env import PolymarketDirectionalEnv
    from polymarket_gym.spaces import N_WINDOW_FEATURES
    from tests.conftest import make_two_phase_bars

    assert "logit_velocity_z" in features.available()
    cfg = EnvConfig(lookback=8, min_bars_per_episode=24, extra_features=("logit_velocity_z",))
    bars = make_two_phase_bars(80, open_price=0.4, close_price=0.6)
    env = PolymarketDirectionalEnv(config=cfg, feed=in_memory_feed_factory(bars, cfg=cfg))
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs["window"].shape == (8, N_WINDOW_FEATURES + 1)
    obs, *_ = env.step(1)
    assert np.isfinite(obs["window"]).all()
