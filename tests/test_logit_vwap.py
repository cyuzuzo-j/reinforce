"""Leakage and integration tests for the ``logit_vwap_expz`` feature."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from polymarket_gym.features import build, discover
from polymarket_gym.features.logit_vwap import LogitVWAPExpZ as _REGISTERED


def _bars(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    close = np.clip(0.5 + np.cumsum(rng.normal(0, 0.02, n)), 0.01, 0.99)
    vol = rng.uniform(0, 1000, n)
    vol[rng.random(n) < 0.2] = 0.0  # exercise zero-volume fallback
    return pd.DataFrame({"close": close, "volume_usd": vol}, index=idx)


@pytest.fixture
def feat():
    # @register replaces the class with its registered instance; build a fresh one.
    return type(_REGISTERED)()


def test_registered():
    discover()
    assert build(["logit_vwap_expz"])[0].name == "logit_vwap_expz"


def test_prefix_invariance(feat):
    """Value at t from full history == value from history[:t+1] (no look-ahead)."""
    df = _bars()
    full = feat.compute(df).to_numpy()
    prefix = np.array([feat.compute(df.iloc[: t + 1]).iloc[-1] for t in range(len(df))])
    np.testing.assert_allclose(full, prefix, rtol=0, atol=1e-12)


def test_future_perturbation_does_not_change_past(feat):
    df = _bars()
    cut = 120
    perturbed = df.copy()
    rng = np.random.default_rng(99)
    perturbed.iloc[cut:, 0] = rng.uniform(0.01, 0.99, len(df) - cut)
    perturbed.iloc[cut:, 1] = rng.uniform(0, 1e6, len(df) - cut)
    a = feat.compute(df).iloc[:cut]
    b = feat.compute(perturbed).iloc[:cut]
    pd.testing.assert_series_equal(a, b)


def test_shifted_target_has_no_contemporaneous_leak(feat):
    """Feature at t is independent of the forward-shifted target y_t = L_{t+1} - L_t.

    Replacing every future price (which defines y_t) leaves z_t unchanged, so any
    in-sample correlation with y cannot come from leaked target information.
    """
    df = _bars()
    logit = np.log(df["close"] / (1 - df["close"]))
    target = logit.shift(-1) - logit
    z = feat.compute(df)
    for t in (50, 100, 150):
        swapped = df.copy()
        swapped.iloc[t + 1:, 0] = 1.0 - swapped.iloc[t + 1:, 0]
        assert feat.compute(swapped).iloc[t] == z.iloc[t]
    assert target.iloc[:-1].notna().all()


def test_output_contract(feat):
    df = _bars()
    window = df.tail(32).copy()
    out = feat.apply(window.copy(), df)
    col = out["logit_vwap_expz"]
    assert not col.isnull().any()
    assert col.shape == (32,)
    assert col.abs().max() <= feat.clip_z


def test_warmup_is_neutral(feat):
    df = _bars(n=feat.window)
    assert (feat.compute(df) == 0.0).all()


def test_env_observation_extends(in_memory_feed_factory):
    from gymnasium.utils.env_checker import check_env

    from polymarket_gym.config import EnvConfig
    from polymarket_gym.env import PolymarketDirectionalEnv
    from polymarket_gym.spaces import N_WINDOW_FEATURES
    from tests.conftest import make_two_phase_bars

    cfg = EnvConfig(
        bar_size="1h", lookback=8, min_bars_per_episode=24,
        extra_features=("logit_vwap_expz",),
    )
    bars = make_two_phase_bars(120, open_price=0.4, close_price=0.6)
    env = PolymarketDirectionalEnv(config=cfg, feed=in_memory_feed_factory(bars, cfg=cfg))
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs["window"].shape == (8, N_WINDOW_FEATURES + 1)
    obs, *_ = env.step(1)
    assert obs["window"].shape == (8, N_WINDOW_FEATURES + 1)
    assert np.isfinite(obs["window"]).all()
