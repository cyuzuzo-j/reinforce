"""Leakage and integrity tests for the ``logit_flow_z_20261203`` feature."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from polymarket_gym.features.logit_flow_20261203 import (
    LogitFlowZScore,
    logit_flow_zscore,
    logit_increments,
)

PARAMS = {
    "drift_window": 12,
    "vol_window": 48,
    "vol_min_periods": 8,
    "prob_eps": 1e-4,
    "clip": 5.0,
}


def _logit_walk(n: int, seed: int) -> pd.DataFrame:
    """Bars whose logit follows an i.i.d. Gaussian random walk (no true predictability)."""
    rng = np.random.default_rng(seed)
    logit = np.cumsum(rng.normal(0.0, 0.05, n))
    close = 1.0 / (1.0 + np.exp(-logit))
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {
            "close": close,
            "volume_usd": rng.uniform(0.0, 1000.0, n),
        },
        index=idx,
    )


def test_prefix_invariance_future_bars_do_not_change_past():
    df = _logit_walk(400, seed=1)
    full = logit_flow_zscore(df, **PARAMS)
    corrupted = df.copy()
    t = 250
    corrupted.iloc[t + 1 :, 0] = 0.999  # violent future repricing
    corrupted.iloc[t + 1 :, 1] = 1e9
    after = logit_flow_zscore(corrupted, **PARAMS)
    pd.testing.assert_series_equal(full.iloc[: t + 1], after.iloc[: t + 1])
    for cut in (10, 60, 199, 399):
        truncated = logit_flow_zscore(df.iloc[: cut + 1], **PARAMS)
        assert truncated.iloc[-1] == pytest.approx(full.iloc[cut], abs=1e-12)


def test_shift_forward_target_has_no_correlation():
    """z_t must not correlate with the forward target Δℓ_{t+1} on an i.i.d. walk.

    A deliberately leaky control (z built from the *shifted-forward* increment)
    must correlate strongly, proving the test has power to detect leakage.
    """
    df = _logit_walk(5000, seed=7)
    z = logit_flow_zscore(df, **PARAMS)
    target = logit_increments(df["close"], PARAMS["prob_eps"]).shift(-1)
    honest = z.corr(target)
    leaky_df = df.copy()
    leaky_df["close"] = df["close"].shift(-1).ffill()
    leaky = logit_flow_zscore(leaky_df, **PARAMS).corr(target)
    assert abs(honest) < 0.05, f"possible leakage: corr={honest:.3f}"
    assert abs(leaky) > 0.15, f"leakage control lacks power: corr={leaky:.3f}"


def test_no_global_statistics_rescaling_invariance_is_local():
    """Appending a high-volatility regime must not rescale earlier z values."""
    calm = _logit_walk(300, seed=3)
    wild = _logit_walk(300, seed=4)
    wild.index = calm.index[-1] + pd.to_timedelta(np.arange(1, 301), unit="h")
    wild["close"] = np.tile([0.1, 0.9], 150)
    joined = pd.concat([calm, wild])
    a = logit_flow_zscore(calm, **PARAMS)
    b = logit_flow_zscore(joined, **PARAMS).iloc[: len(calm)]
    pd.testing.assert_series_equal(a, b, check_freq=False)


def test_transform_integrity_and_edge_cases():
    df = _logit_walk(80, seed=5)
    df.iloc[5:20, 1] = 0.0  # zero-volume stretch
    df.iloc[30, 0] = 0.0  # boundary prices must be clipped, not inf
    df.iloc[31, 0] = 1.0
    window = df.tail(16).copy()
    out = LogitFlowZScore().apply(window.copy(), df)
    assert "logit_flow_z_20261203" in out.columns
    assert out.shape == (16, 3)
    assert np.isfinite(out["logit_flow_z_20261203"]).all()
    assert out["logit_flow_z_20261203"].abs().max() <= 5.0


def test_constant_price_gives_zero():
    df = _logit_walk(60, seed=6)
    df["close"] = 0.42
    z = logit_flow_zscore(df, **PARAMS)
    assert (z == 0.0).all()


def test_gym_env_with_logit_flow_passes_check_env(in_memory_feed_factory):
    from gymnasium.utils.env_checker import check_env

    from polymarket_gym.config import EnvConfig
    from polymarket_gym.env import PolymarketDirectionalEnv
    from polymarket_gym.spaces import N_WINDOW_FEATURES
    from tests.conftest import make_two_phase_bars

    cfg = EnvConfig(
        bar_size="1h",
        lookback=8,
        min_bars_per_episode=24,
        extra_features=("logit_flow_z_20261203",),
    )
    env = PolymarketDirectionalEnv(
        config=cfg,
        feed=in_memory_feed_factory(
            make_two_phase_bars(120, open_price=0.4, close_price=0.6), cfg=cfg
        ),
    )
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs["window"].shape == (8, N_WINDOW_FEATURES + 1)
    obs, *_ = env.step(2)
    assert np.isfinite(obs["window"]).all()
