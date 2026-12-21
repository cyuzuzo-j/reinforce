"""Leakage and correctness tests for the logit-space features."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from polymarket_gym.features import FeatureTransform, available, build, get
from polymarket_gym.features.logit_flow_20261214 import (
    LogitFlowImbalance,
    LogitReturnZ,
    logit_returns,
)

# ``@register`` replaces each class with its registered default instance.
FEATURES = [LogitReturnZ, LogitFlowImbalance]
IDS = [f.name for f in FEATURES]


def _random_walk_bars(n: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    logit = np.cumsum(rng.normal(0.0, 0.08, n))
    close = 1.0 / (1.0 + np.exp(-logit))
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume_usd": rng.exponential(500.0, n),
            "volume_tokens": rng.exponential(1000.0, n),
            "n_trades": rng.integers(0, 40, n),
            "hl_range": 0.0,
            "rv": 0.0,
        },
        index=idx,
    )


def test_registered_and_protocol_compliant():
    names = available()
    for f in FEATURES:
        assert f.name in names
        assert isinstance(get(f.name), FeatureTransform)
    assert [f.name for f in build(IDS)] == IDS


@pytest.mark.parametrize("feat", FEATURES, ids=IDS)
def test_prefix_invariance(feat):
    """Value at t computed on history[:t+1] equals value at t on full history."""
    df = _random_walk_bars()
    full = feat.compute(df).to_numpy()
    for t in range(0, len(df), 7):
        prefix = feat.compute(df.iloc[: t + 1]).to_numpy()
        np.testing.assert_array_equal(prefix[-1], full[t])


@pytest.mark.parametrize("feat", FEATURES, ids=IDS)
def test_future_perturbation_does_not_change_past(feat):
    df = _random_walk_bars()
    cut = 200
    tampered = df.copy()
    rng = np.random.default_rng(99)
    tampered.iloc[cut + 1 :, tampered.columns.get_loc("close")] = rng.uniform(
        0.01, 0.99, len(df) - cut - 1
    )
    tampered.iloc[cut + 1 :, tampered.columns.get_loc("volume_usd")] = 1e9
    a = feat.compute(df).to_numpy()[: cut + 1]
    b = feat.compute(tampered).to_numpy()[: cut + 1]
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("feat", FEATURES, ids=IDS)
def test_shifted_target_has_no_leak(feat):
    """corr(f_t, r_{t+1}) ~ 0 on a driftless walk; a leaky control is caught."""
    df = _random_walk_bars(n=3000, seed=11)
    r = logit_returns(df["close"])
    target = r.shift(-1)  # next-bar logit return
    f = feat.compute(df)
    honest = f.corr(target)
    leaky = feat.compute(df.assign(close=df["close"].shift(-1).ffill())).corr(target)
    assert abs(honest) < 0.08, f"honest corr {honest:.3f} suggests leakage"
    # A one-bar leak diluted over k=12 bars gives corr ~ 1/sqrt(12) ~ 0.29;
    # 0.2 is still >10 sigma above the sampling noise (~0.018 at n=3000).
    assert abs(leaky) > 0.2, f"control corr {leaky:.3f}: test lacks power"


@pytest.mark.parametrize("feat", FEATURES, ids=IDS)
def test_handles_flat_and_boundary_markets(feat):
    df = _random_walk_bars(n=60)
    df["close"] = 0.5
    df.iloc[30:, df.columns.get_loc("close")] = 1.0  # resolves to boundary
    df["volume_usd"] = 0.0
    out = feat.compute(df)
    assert np.isfinite(out.to_numpy()).all()
    assert out.abs().max() <= 5.0


def test_logit_scales_boundary_moves():
    near_mid = logit_returns(pd.Series([0.50, 0.51])).iloc[1]
    near_edge = logit_returns(pd.Series([0.97, 0.98])).iloc[1]
    assert near_edge > 5 * near_mid


def test_apply_writes_window_column():
    df = _random_walk_bars(n=80)
    window = df.tail(16).copy()
    for f in FEATURES:
        out = f.apply(window.copy(), df)
        assert out[f.name].dtype == np.float32
        assert out.index.equals(window.index)


def test_env_observation_space_with_logit_features(in_memory_feed_factory):
    from gymnasium.utils.env_checker import check_env

    from polymarket_gym.config import EnvConfig
    from polymarket_gym.env import PolymarketDirectionalEnv
    from polymarket_gym.spaces import N_WINDOW_FEATURES
    from tests.conftest import make_two_phase_bars

    cfg = EnvConfig(
        bar_size="1h", lookback=8, min_bars_per_episode=24, extra_features=tuple(IDS)
    )
    bars = make_two_phase_bars(120, open_price=0.4, close_price=0.6)
    env = PolymarketDirectionalEnv(config=cfg, feed=in_memory_feed_factory(bars, cfg=cfg))
    assert env.observation_space["window"].shape == (8, N_WINDOW_FEATURES + 2)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    for _ in range(20):
        obs, _, terminated, _, _ = env.step(1)
        assert env.observation_space.contains(obs)
        assert np.isfinite(obs["window"]).all()
        if terminated:
            break
