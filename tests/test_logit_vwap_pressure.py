"""Tests for ``logit_vwap_pressure``: correctness, imputation, and look-ahead safety."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from polymarket_gym.features.logit_vwap_pressure import (
    LogitVWAPPressure,
    raw_logit_gap,
    rolling_zscore,
)

NAME = "logit_vwap_pressure"


def _bars(n: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    close = np.clip(0.5 + np.cumsum(rng.normal(0, 0.01, n)), 0.02, 0.98)
    vwap = np.clip(close + rng.normal(0, 0.005, n), 0.01, 0.99)
    tokens = rng.uniform(10, 1000, n)
    tokens[rng.random(n) < 0.15] = 0.0  # idle bars with no trades
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 0.005,
            "low": close - 0.005,
            "close": close,
            "volume_usd": vwap * tokens,
            "volume_tokens": tokens,
            "n_trades": (tokens > 0).astype(np.int64) * 5,
            "hl_range": 0.01,
            "rv": 0.0,
        },
        index=idx,
    )


def _full_feature(hist: pd.DataFrame) -> pd.Series:
    out = LogitVWAPPressure().apply(hist.copy(), hist.copy())
    return out[NAME]


def test_registered_and_name_matches_column():
    from polymarket_gym.features import available, get

    assert NAME in available()
    out = get(NAME).apply(_bars().tail(32).copy(), _bars())
    assert NAME in out.columns


def test_output_shape_finite_and_bounded():
    hist = _bars()
    window = hist.tail(32).copy()
    out = LogitVWAPPressure().apply(window.copy(), hist)
    vals = out[NAME].to_numpy()
    assert vals.shape == (32,)
    assert not out[NAME].isna().any()
    assert np.isfinite(vals).all()
    assert np.abs(vals).max() <= 5.0
    assert out[NAME].dtype == np.float32


def test_zero_volume_bars_have_zero_raw_gap():
    hist = _bars()
    gap = raw_logit_gap(hist, 1e-4)
    idle = hist["volume_tokens"] == 0.0
    assert idle.any()
    assert (gap[idle] == 0.0).all()
    assert not gap.isna().any()


def test_raw_gap_sign_matches_pressure():
    hist = _bars(20)
    hist["volume_tokens"] = 100.0
    hist["close"] = 0.6
    hist["volume_usd"] = 0.5 * 100.0  # vwap 0.5 < close => buy pressure
    gap = raw_logit_gap(hist, 1e-4)
    expected = np.log(0.6 / 0.4) - 0.0
    np.testing.assert_allclose(gap.to_numpy(), expected, rtol=1e-12)


@pytest.mark.parametrize("t", [5, 40, 120, 250])
def test_truncation_invariance_no_lookahead(t):
    """Value at bar t must equal the value computed with history ending at t."""
    hist = _bars()
    full = _full_feature(hist)
    truncated = _full_feature(hist.iloc[: t + 1])
    assert full.iloc[t] == truncated.iloc[t]
    np.testing.assert_array_equal(full.iloc[: t + 1].to_numpy(), truncated.to_numpy())


def test_future_shock_does_not_change_past():
    hist = _bars()
    base = _full_feature(hist)
    shocked = hist.copy()
    cut = 150
    shocked.iloc[cut:, shocked.columns.get_loc("close")] = 0.99
    shocked.iloc[cut:, shocked.columns.get_loc("volume_usd")] *= 0.01
    after = _full_feature(shocked)
    np.testing.assert_array_equal(base.iloc[:cut].to_numpy(), after.iloc[:cut].to_numpy())
    assert not np.array_equal(base.iloc[cut:].to_numpy(), after.iloc[cut:].to_numpy())


def test_shifted_target_is_not_leaked():
    """Append a forward-shifted target column; the feature must be unaffected
    and must not be mechanically equal to (or perfectly correlated with) it."""
    hist = _bars(600)
    target = np.log(hist["close"]).diff().shift(-1)  # next-bar return (future)
    with_target = hist.assign(target_fwd=target)
    a = _full_feature(hist)
    b = _full_feature(with_target)
    np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())
    valid = target.notna()
    corr = np.corrcoef(a[valid].to_numpy(float), target[valid].to_numpy(float))[0, 1]
    assert abs(corr) < 0.3


def test_rolling_zscore_is_trailing_only():
    x = pd.Series(np.arange(100, dtype=float))
    z = rolling_zscore(x, window=10, min_periods=5)
    x2 = x.copy()
    x2.iloc[60:] = 1e6
    z2 = rolling_zscore(x2, window=10, min_periods=5)
    np.testing.assert_array_equal(z.iloc[:60].to_numpy(), z2.iloc[:60].to_numpy())
    assert (z.iloc[:4] == 0.0).all()  # warm-up imputed to neutral 0


def test_env_integration_reset_and_step(in_memory_feed_factory):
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
