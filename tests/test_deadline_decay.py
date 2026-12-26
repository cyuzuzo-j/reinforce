"""Tests for ``deadline_decay`` and for the ``hours_to_end`` column it reads."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from polymarket_gym import spaces
from polymarket_gym.config import EnvConfig
from polymarket_gym.data import build_bars
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.features import available, get
from polymarket_gym.features.deadline_decay import DeadlineDecay
from polymarket_gym.feed import Bar, InMemoryFeed, MarketMeta

NAME = "deadline_decay"
END = pd.Timestamp("2026-01-09 12:00", tz="UTC")  # 204 hours after the first bar
CUTS = [0, 1, 31, 60, 120, 180, 190]


def _trades(seed: int = 0, n: int = 1500) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    seconds = np.sort(rng.integers(0, 200 * 3600, n))
    return pd.DataFrame({
        "datetime": pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(seconds, "s"),
        "price": np.clip(0.4 + np.cumsum(rng.normal(0, 0.01, n)), 0.02, 0.98),
        "usd_amount": rng.uniform(1, 50, n),
        "token_amount": rng.uniform(1, 50, n),
    })


def _bars(trades: pd.DataFrame | None = None, end: pd.Timestamp = END) -> pd.DataFrame:
    bars = build_bars(_trades() if trades is None else trades, "1h", end)
    return bars.assign(hours_to_end=spaces._hours_to_end(bars.index, end, "1h"))


def _env(df: pd.DataFrame, **cfg_kw) -> PolymarketDirectionalEnv:
    cfg = EnvConfig(initial_cash=1.0, extra_features=(NAME,), **cfg_kw)
    records = df.drop(columns="hours_to_end").to_dict("records")
    bars = [Bar(ts=ts, **row) for ts, row in zip(df.index, records, strict=True)]
    return PolymarketDirectionalEnv(
        cfg, InMemoryFeed(bars, MarketMeta("m", "q", END, 1.0, len(bars)), cfg))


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
    df = _bars()
    assert len(df) == 200
    assert not _leaks(DeadlineDecay().compute, df)


def test_perturbation_test_catches_planted_leaks():
    f, df = DeadlineDecay(), _bars()
    assert _leaks(_future_return, df)
    assert _leaks(lambda d: f.compute(d) + 0.01 * _future_return(d), df)
    assert _leaks(lambda d: f.compute(d.shift(-1).ffill()), df)
    # A clock that counts down to the last trade instead of the stated deadline.
    assert _leaks(lambda d: f.compute(d.assign(hours_to_end=np.arange(len(d))[::-1])), df)


def test_later_trades_never_change_a_value():
    """The same check on raw trades. Trading may also stop early without a trace."""
    trades = _trades()
    full = DeadlineDecay().compute(_bars(trades))
    for t in (5, 40, 90, 180):
        past = trades["datetime"] < full.index[t] + pd.Timedelta("1h")
        moved = trades.assign(price=np.where(past, trades["price"], 0.99))
        for other in (trades[past], moved):
            got = DeadlineDecay().compute(_bars(other))
            assert np.array_equal(got.iloc[: t + 1], full.iloc[: t + 1])


def test_known_values():
    df = pd.DataFrame({"close": [0.75, 0.75, 0.75, 0.75, 0.4, 0.4],
                       "hours_to_end": [48.0, 24.0, 5.0, 0.0, 1e9, 240.0]})
    want = [0.25, 0.75, 0.75, 0.75, 0.0, 0.6**0.9 - 0.6]  # 0.75 falls to 1 - 0.25**0.5 = 0.5
    assert np.allclose(DeadlineDecay().compute(df), want, atol=1e-6)


def test_is_the_expected_fall_under_a_constant_arrival_rate():
    """If the price is fair, the decay on survival is what the jumps to 1 pay for."""
    rate, hours = 0.01, 100.0
    now, later = (1 - np.exp(-rate * h) for h in (hours, hours - 24))
    out = DeadlineDecay().compute(pd.DataFrame({"close": [now], "hours_to_end": [hours]}))
    assert out.iloc[0] == pytest.approx(now - later)
    survive = np.exp(-rate * 24)
    assert survive * -out.iloc[0] + (1 - survive) * (1 - now) == pytest.approx(0.0, abs=1e-12)


def test_unknown_deadline_is_an_error_not_a_zero():
    bars = _bars().drop(columns="hours_to_end")
    nan = spaces._hours_to_end(bars.index, None, "1h")
    assert np.isnan(nan).all()
    with pytest.raises(ValueError, match="scheduled end"):
        DeadlineDecay().compute(bars.assign(hours_to_end=nan))


def test_no_state_crosses_markets_and_inputs_are_kept():
    a, b, f = _bars(_trades(1)), _bars(_trades(2)), get(NAME)
    before = b.copy()
    alone = f.compute(b)
    f.compute(a)
    pd.testing.assert_series_equal(f.compute(b), alone)
    pd.testing.assert_frame_equal(b, before)


def test_env_pairs_feature_with_the_return_after_the_action():
    df = _bars()
    feature = DeadlineDecay().compute(df).to_numpy()
    env = _env(df)
    obs, _ = env.reset(seed=0)
    last = env.cfg.lookback - 1  # newest bar visible at reset
    for t in range(last, last + 20):
        assert obs["window"][-1, -1] == pytest.approx(feature[t], abs=1e-6)
        assert obs["window"][-1, 0] == np.float32(df["close"].iloc[t])
        obs, reward, _, _, info = env.step(2)
        assert info["bar_open"] == df["open"].iloc[t + 1]
        if t == last:  # the first buy fills at the next open and is marked at its close
            nxt = df.iloc[t + 1]
            want = nxt["close"] / (nxt["open"] * (1 + env.cfg.fee_rate)) - 1
            assert reward == pytest.approx(want)


def test_shortened_history_changes_no_value(monkeypatch):
    """``history_bars`` is only a speed-up."""
    env = _env(_bars())
    env.reset(seed=0)
    for _ in range(60):
        env.step(1)
    history = env.feed.history()
    fast = spaces._extra_features_block(history, env.cfg, END)
    monkeypatch.setattr(get(NAME), "history_bars", None)
    assert np.array_equal(fast, spaces._extra_features_block(history, env.cfg, END))


def test_gymnasium_api():
    env = _env(_bars(), half_spread=0.005, fill_idle_bars=False)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs["window"].shape == (32, 8)
    assert obs["window"].dtype == np.float32
    assert env.observation_space.contains(obs)
    assert env.observation_space.contains(env.step(2)[0])


@pytest.mark.parametrize(
    ("question", "created", "want"),
    [
        ("Will X resign by July 31?", "2025-07-15", "2025-08-01 04:00"),
        ("X by end of March?", "2026-03-02", "2026-04-01 04:00"),
        ("X announced by January 15?", "2025-12-17", "2026-01-16 05:00"),
        ("X before March 5, 2026?", "2026-02-01", "2026-03-05 05:00"),
        ("X before September?", "2025-08-01", "2025-09-01 04:00"),
        ("Will the fight be won by decision?", "2026-10-31", None),
        ("Exact Margin: Tulane by 1-6", "2026-10-12", None),
        ("X by June 31?", "2026-06-01", None),
    ],
)
def test_deadline_is_read_from_the_question(monkeypatch, question, created, want):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    monkeypatch.delitem(sys.modules, "build_deadline_sample_20261226", raising=False)
    from build_deadline_sample_20261226 import deadline

    got = deadline(question, pd.Timestamp(created + " 12:00", tz="UTC"))
    assert pd.isna(got) if want is None else got == pd.Timestamp(want, tz="UTC")
