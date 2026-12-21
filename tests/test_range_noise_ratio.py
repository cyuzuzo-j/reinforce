"""Tests for ``range_noise_ratio``: correctness, imputation, look-ahead safety, env API."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from polymarket_gym.features.range_noise_ratio import RangeNoiseRatio

NAME = "range_noise_ratio"


def _bars(n: int = 300, seed: int = 3, churn: float = 0.01, drift: float = 0.01) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    close = np.clip(0.5 * np.exp(np.cumsum(rng.normal(0, drift, n))), 0.02, 0.98)
    half = np.abs(rng.normal(0, churn, n))
    return pd.DataFrame(
        {
            "open": close,
            "high": np.clip(close * np.exp(half), None, 0.999),
            "low": close * np.exp(-half),
            "close": close,
            "volume_usd": rng.uniform(10, 100, n),
            "volume_tokens": rng.uniform(10, 100, n),
            "n_trades": np.full(n, 5, dtype=np.int64),
            "hl_range": 2 * half * close,
            "rv": 0.0,
        },
        index=idx,
    )


def _feature(hist: pd.DataFrame) -> pd.Series:
    return RangeNoiseRatio().compute(hist)


def test_registered_and_name_matches_column():
    from polymarket_gym.features import available, get

    assert NAME in available()
    hist = _bars()
    out = get(NAME).apply(hist.tail(32).copy(), hist)
    assert NAME in out.columns


def test_shape_finite_bounded_dtype():
    hist = _bars()
    out = RangeNoiseRatio().apply(hist.tail(32).copy(), hist)[NAME]
    assert out.shape == (32,)
    assert out.dtype == np.float32
    assert np.isfinite(out.to_numpy()).all()
    assert (out.abs() <= 5.0).all()


def test_sign_churn_vs_travel():
    churn = _feature(_bars(churn=0.05, drift=0.002)).iloc[50:]
    travel = _feature(_bars(churn=0.0005, drift=0.03)).iloc[50:]
    assert (churn > 0).all()
    assert (travel < 0).all()


def test_idle_market_is_zero():
    hist = _bars()
    for c in ("open", "high", "low", "close"):
        hist[c] = 0.4
    assert (_feature(hist) == 0.0).all()


def test_warmup_is_zero():
    out = _feature(_bars())
    assert (out.iloc[:7] == 0.0).all()


@pytest.mark.parametrize("t", [5, 30, 120, 299])
def test_truncation_invariance(t):
    hist = _bars()
    full = _feature(hist)
    trunc = _feature(hist.iloc[: t + 1])
    assert full.iloc[t] == trunc.iloc[t]


def test_future_shock_does_not_leak():
    hist = _bars()
    base = _feature(hist)
    shocked = hist.copy()
    shocked.iloc[150:, :4] = shocked.iloc[150:, :4] * 0.5
    after = _feature(shocked)
    pd.testing.assert_series_equal(base.iloc[:150], after.iloc[:150])
    assert not base.iloc[150:].equals(after.iloc[150:])


def test_shifted_target_cannot_enter_feature():
    hist = _bars()
    base = _feature(hist)
    leaky = hist.copy()
    leaky["target"] = np.log(leaky["close"]).diff().shift(-1)  # future return
    pd.testing.assert_series_equal(base, _feature(leaky))
    corr = base.iloc[20:-1].corr(leaky["target"].iloc[20:-1].abs())
    assert abs(corr) < 0.3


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
    obs, _, _, _, _ = env.step(2)
    assert env.observation_space.contains(obs)
    assert np.isfinite(obs["window"]).all()
