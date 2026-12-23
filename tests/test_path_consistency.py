"""Tests for ``path_consistency`` and the opt-in fill settings it is scored with."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from polymarket_gym.config import EnvConfig
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.execution import SimulatedVenue
from polymarket_gym.features import available, get
from polymarket_gym.features.path_consistency import PathConsistency
from polymarket_gym.feed import Bar, InMemoryFeed, MarketMeta

NAME = "path_consistency"
CUTS = [0, 1, 31, 60, 167, 168, 250, 398]


def _bars(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 1 / (1 + np.exp(-np.cumsum(rng.normal(0, 0.1, n))))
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
    assert not _leaks(PathConsistency().compute, _bars())


def test_perturbation_test_catches_a_planted_leak():
    f = PathConsistency()
    assert _leaks(_future_return, _bars())
    assert _leaks(lambda d: f.compute(d) + 0.01 * _future_return(d), _bars())
    assert _leaks(lambda d: f.compute(d.assign(close=d["close"].shift(-1))), _bars())


def test_matches_a_direct_loop():
    df, f = _bars(), PathConsistency()
    p = df["close"].clip(f.eps, 1 - f.eps).to_numpy()
    out = f.compute(df).to_numpy()
    for t in (0, 1, 31, 167, 168, 169, 399):
        d = np.diff(p[max(0, t - 168) : t + 1])
        up, down = (d > f.min_step).sum(), (d < -f.min_step).sum()
        assert out[t] == pytest.approx((up - down) / (up + down + 10), abs=1e-6)


def test_a_grind_and_a_jump_of_equal_size_differ():
    df, f = _bars(200), PathConsistency()
    grind = f.compute(df.assign(close=np.linspace(0.3, 0.7, 200))).iloc[-1]
    jump = f.compute(df.assign(close=np.where(np.arange(200) < 100, 0.3, 0.7))).iloc[-1]
    assert grind == pytest.approx(168 / 178)
    assert jump == pytest.approx(1 / 11)


def test_flat_bouncing_and_rounding_noise_are_neutral():
    df, f = _bars(200), PathConsistency()
    i = np.arange(200)
    assert (f.compute(df.assign(close=0.4)) == 0).all()
    assert (f.compute(df.assign(close=0.4 + 1e-5 * i)) == 0).all()
    assert f.compute(df.assign(close=0.4 + 0.01 * (i % 2))).abs().max() < 0.1


def test_yes_no_symmetry_and_missing_prices():
    df, f = _bars(), PathConsistency()
    assert np.allclose(f.compute(df), -f.compute(df.assign(close=1 - df["close"])), atol=1e-6)
    gap = df.copy()
    gap.iloc[200:205, gap.columns.get_loc("close")] = np.nan
    filled = gap.assign(close=gap["close"].ffill())
    pd.testing.assert_series_equal(f.compute(gap), f.compute(filled))


def test_apply_equals_full_history_and_keeps_input():
    df, f = _bars(), get(NAME)
    before = df.copy()
    for end in (32, 100, 199, 200, 201, 400):
        hist = df.iloc[:end]
        got = f.apply(hist.tail(32).copy(), hist)[NAME]
        assert got.dtype == np.float32
        assert np.array_equal(got, f.compute(hist).tail(32))
    pd.testing.assert_frame_equal(df, before)


def test_no_state_crosses_markets():
    a, b, f = _bars(seed=1), _bars(seed=2), get(NAME)
    alone = f.compute(b)
    f.compute(a)
    pd.testing.assert_series_equal(f.compute(b), alone)


def test_env_pairs_feature_with_the_return_after_the_action():
    df = _bars()
    feature = PathConsistency().compute(df).to_numpy()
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


def test_gymnasium_api():
    env = _env(_bars(), half_spread=0.01, fill_idle_bars=False)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs["window"].shape == (32, 8)
    assert obs["window"].dtype == np.float32
    assert env.observation_space.contains(obs)
    assert env.observation_space.contains(env.step(2)[0])


def _bar(open_: float, n_trades: int = 1) -> Bar:
    ts = pd.Timestamp("2024-01-01", tz="UTC")
    return Bar(ts, open_, open_, open_, open_, 1.0, 1.0, n_trades, 0.0, 0.0)


def test_half_spread_is_paid_on_both_sides():
    cfg = EnvConfig(fee_bps=0.0, half_spread=0.01)
    buy = SimulatedVenue().submit(2, _bar(0.5), 0.0, 1.0, cfg)
    sell = SimulatedVenue().submit(0, _bar(0.5), 2.0, 0.0, cfg)
    assert buy.fill_price == pytest.approx(0.51)
    assert buy.tokens_delta == pytest.approx(1 / 0.51)
    assert sell.fill_price == pytest.approx(0.49)
    assert sell.cash_delta == pytest.approx(0.98)


def test_spread_never_leaves_the_price_range():
    cfg = EnvConfig(fee_bps=0.0, half_spread=0.01)
    assert SimulatedVenue().submit(2, _bar(0.999), 0.0, 1.0, cfg).fill_price == 1.0
    assert SimulatedVenue().submit(0, _bar(0.001), 1.0, 0.0, cfg).cash_delta == 0.0


def test_idle_bars_do_not_fill_when_disabled():
    strict, default = EnvConfig(fill_idle_bars=False), EnvConfig()
    idle = _bar(0.5, n_trades=0)
    for action, tokens, cash in ((2, 0.0, 1.0), (0, 1.0, 0.0)):
        assert SimulatedVenue().submit(action, idle, tokens, cash, strict).tokens_delta == 0.0
        assert SimulatedVenue().submit(action, idle, tokens, cash, default).tokens_delta != 0.0
        assert SimulatedVenue().submit(action, _bar(0.5), tokens, cash, strict).tokens_delta != 0
