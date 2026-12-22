"""Tests for ``logit_channel_position`` and the ``mask_clock`` option."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from polymarket_gym.config import EnvConfig
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.features import available, get
from polymarket_gym.features.logit_channel import LogitChannelPosition
from polymarket_gym.feed import Bar, InMemoryFeed, MarketMeta

NAME = "logit_channel_position"
CUTS = [0, 23, 24, 60, 167, 168, 250, 398]


def _bars(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    logit = np.cumsum(rng.normal(0, 0.1, n))
    close = 1 / (1 + np.exp(-logit))
    open_ = np.clip(close + rng.normal(0, 0.005, n), 0.001, 0.999)
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close),
            "low": np.minimum(open_, close),
            "close": close,
            "volume_usd": rng.uniform(10, 100, n),
            "volume_tokens": rng.uniform(10, 100, n),
            "n_trades": np.full(n, 5),
            "hl_range": np.abs(open_ - close),
            "rv": 0.0,
        },
        index=pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC", name="ts"),
    )


def _env(df: pd.DataFrame, **cfg_kw) -> PolymarketDirectionalEnv:
    cfg = EnvConfig(initial_cash=1.0, extra_features=(NAME,), **cfg_kw)
    bars = [Bar(ts=ts, **row) for ts, row in zip(df.index, df.to_dict("records"), strict=True)]
    meta = MarketMeta("m", "q", df.index[-1], 1.0, len(bars))
    return PolymarketDirectionalEnv(cfg, InMemoryFeed(bars, meta, cfg))


def _leaks(compute, df: pd.DataFrame) -> bool:
    """True if replacing or removing rows after t changes any value up to t."""
    full = np.asarray(compute(df))
    for t in CUTS:
        shocked = df.astype(float)
        shocked.iloc[t + 1 :] = shocked.iloc[t + 1 :].to_numpy()[::-1] * 0.5
        for other in (shocked, df.iloc[: t + 1]):
            if not np.array_equal(full[: t + 1], np.asarray(compute(other))[: t + 1]):
                return True
    return False


def _future_return(df: pd.DataFrame) -> pd.Series:
    """Price change earned by an order placed after bar t: next open to next close."""
    return (df["close"].shift(-1) - df["open"].shift(-1)).fillna(0.0)


def test_registered():
    assert NAME in available()


def test_perturbing_the_future_changes_nothing():
    assert not _leaks(LogitChannelPosition().compute, _bars())


def test_perturbation_test_catches_a_planted_leak():
    feature = LogitChannelPosition()
    assert _leaks(_future_return, _bars())
    assert _leaks(lambda d: feature.compute(d) + 0.01 * _future_return(d), _bars())
    assert _leaks(lambda d: feature.compute(d.assign(close=d["close"].shift(-1))), _bars())


def test_matches_a_direct_loop():
    df = _bars()
    f = LogitChannelPosition()
    p = df["close"].clip(f.eps, 1 - f.eps).to_numpy()
    x = np.log(p / (1 - p))
    out = f.compute(df).to_numpy()
    for t in (23, 100, 167, 168, 399):
        w = x[max(0, t - 167) : t + 1]
        want = (2 * x[t] - w.max() - w.min()) / max(w.max() - w.min(), f.min_width)
        assert out[t] == pytest.approx(want, abs=1e-6)


def test_extremes_quiet_market_and_warm_up():
    df = _bars()
    up = LogitChannelPosition().compute(df.assign(close=np.linspace(0.1, 0.9, len(df))))
    down = LogitChannelPosition().compute(df.assign(close=np.linspace(0.9, 0.1, len(df))))
    flat = LogitChannelPosition().compute(df.assign(close=0.4))
    assert (up.iloc[:23] == 0).all()
    assert np.allclose(up.iloc[23:], 1.0)
    assert np.allclose(down.iloc[23:], -1.0)
    assert (flat == 0).all()


def test_one_tick_in_a_quiet_market_is_damped():
    close = np.full(400, 0.50)
    close[-1] = 0.51
    out = LogitChannelPosition().compute(_bars().assign(close=close))
    assert 0 < out.iloc[-1] < 0.25


def test_yes_no_symmetry():
    df = _bars()
    f = LogitChannelPosition()
    assert np.allclose(f.compute(df), -f.compute(df.assign(close=1 - df["close"])), atol=1e-6)


def test_missing_prices_are_carried_forward():
    df = _bars()
    df.iloc[200:205, df.columns.get_loc("close")] = np.nan
    filled = df.assign(close=df["close"].ffill())
    f = LogitChannelPosition()
    pd.testing.assert_series_equal(f.compute(df), f.compute(filled))


def test_apply_equals_full_history_and_keeps_input():
    df = _bars()
    before = df.copy()
    f = get(NAME)
    for end in (32, 100, 199, 200, 201, 400):
        hist = df.iloc[:end]
        got = f.apply(hist.tail(32).copy(), hist)[NAME]
        assert got.dtype == np.float32
        assert np.array_equal(got, f.compute(hist).tail(32))
    pd.testing.assert_frame_equal(df, before)


def test_no_state_crosses_markets():
    a, b = _bars(seed=1), _bars(seed=2)
    f = get(NAME)
    alone = f.compute(b)
    f.compute(a)
    pd.testing.assert_series_equal(f.compute(b), alone)


def test_env_pairs_feature_with_the_return_after_the_action():
    df = _bars()
    feature = LogitChannelPosition().compute(df).to_numpy()
    env = _env(df)
    obs, _ = env.reset(seed=0)
    last = env.cfg.lookback - 1  # newest bar visible at reset
    for t in range(last, last + 20):
        assert obs["window"][-1, -1] == feature[t]
        assert obs["window"][-1, 0] == np.float32(df["close"].iloc[t])
        obs, reward, _, _, info = env.step(2)
        assert info["bar_open"] == df["open"].iloc[t + 1]
        if t == last:  # the first buy fills at the next open and is marked at its close
            nxt = df.iloc[t + 1]
            want = nxt["close"] / (nxt["open"] * (1 + env.cfg.fee_rate)) - 1
            assert reward == pytest.approx(want)


@pytest.mark.parametrize("mask", [False, True])
def test_gymnasium_api(mask):
    env = _env(_bars(), mask_clock=mask)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs["window"].shape == (32, 8)
    assert obs["window"].dtype == np.float32
    assert env.observation_space.contains(obs)
    assert env.observation_space.contains(env.step(2)[0])


def test_mask_clock_hides_episode_length():
    """Markets that differ only in how long they will last must look the same."""

    def scalars(n_bars: int, mask: bool) -> np.ndarray:
        env = _env(_bars(400).iloc[:n_bars], mask_clock=mask)
        first, _ = env.reset(seed=0)
        return np.stack([first["scalars"], env.step(1)[0]["scalars"]])

    assert np.array_equal(scalars(400, True), scalars(100, True))
    assert not np.array_equal(scalars(400, False), scalars(100, False))


def test_mask_clock_is_off_by_default():
    assert EnvConfig().mask_clock is False
    assert replace(EnvConfig(), mask_clock=True).mask_clock is True
