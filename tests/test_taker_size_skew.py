"""Tests for ``taker_size_skew`` and the taker columns of ``build_bars`` it reads."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.features import available, get
from polymarket_gym.features.taker_size_skew import TakerSizeSkew
from polymarket_gym.feed import Bar, HistoricalFeed, InMemoryFeed, MarketMeta

NAME = "taker_size_skew"
CUTS = [0, 1, 22, 23, 24, 60, 150, 198]


def _trades(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """200 hours of trades with a quiet gap of more than one window."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-01", tz="UTC")
    seconds = np.sort(rng.integers(0, 200 * 3600, n))
    trades = pd.DataFrame(
        {
            "datetime": start + pd.to_timedelta(seconds, "s"),
            "price": np.clip(0.5 + np.cumsum(rng.normal(0, 0.003, n)), 0.02, 0.98),
            "usd_amount": rng.uniform(1, 50, n),
            "token_amount": rng.lognormal(3, 1.5, n),
            "side": rng.choice(["BUY", "SELL"], n),
        }
    )
    hour = seconds // 3600
    return trades[(hour < 100) | (hour >= 130)].reset_index(drop=True)


def _bars(trades: pd.DataFrame | None = None, seed: int = 0) -> pd.DataFrame:
    trades = _trades(seed=seed) if trades is None else trades
    return build_bars(trades, "1h", pd.Timestamp("2026-03-01", tz="UTC"))


def _env(df: pd.DataFrame, **cfg_kw) -> PolymarketDirectionalEnv:
    cfg = EnvConfig(initial_cash=1.0, extra_features=(NAME,), **cfg_kw)
    bars = [Bar(ts=ts, **row) for ts, row in zip(df.index, df.to_dict("records"), strict=True)]
    return PolymarketDirectionalEnv(
        cfg, InMemoryFeed(bars, MarketMeta("m", "q", df.index[-1], 1.0, len(bars)), cfg))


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
    assert not _leaks(TakerSizeSkew().compute, df)


def test_perturbation_test_catches_planted_leaks():
    f, df = TakerSizeSkew(), _bars()
    assert _leaks(_future_return, df)
    assert _leaks(lambda d: f.compute(d) + 0.01 * _future_return(d), df)
    assert _leaks(lambda d: f.compute(d.shift(-1).fillna(0.0)), df)


def test_trades_after_a_bar_never_change_it():
    """The same check on raw trades, so the new bar columns are covered too."""
    trades = _trades()
    full = TakerSizeSkew().compute(_bars(trades))
    for t in (0, 5, 23, 24, 90, 180):
        cut = full.index[t] + pd.Timedelta("1h")
        past = trades["datetime"] < cut
        flipped = trades.copy()
        flipped.loc[~past, "side"] = "BUY"
        flipped.loc[~past, "token_amount"] *= 50.0
        for other in (trades[past], flipped):
            got = TakerSizeSkew().compute(_bars(other))
            assert np.array_equal(got.iloc[: t + 1], full.iloc[: t + 1])


def test_matches_a_direct_calculation_from_trades():
    trades = _trades()
    sign = np.where(trades["side"] == "BUY", 1.0, -1.0)
    size, hour = trades["token_amount"].to_numpy(), trades["datetime"].dt.floor("1h")
    out = TakerSizeSkew().compute(_bars(trades))
    for t in (0, 1, 23, 24, 99, 110, 199):
        ts = out.index[t]
        m = ((hour <= ts) & (hour > ts - pd.Timedelta("24h"))).to_numpy()
        n = m.sum()
        gap = np.average(sign[m], weights=size[m]) - sign[m].mean()
        assert out.iloc[t] == pytest.approx(gap * n / (n + 10))


def test_zero_when_size_carries_no_direction():
    trades, f = _trades(), TakerSizeSkew()
    assert np.allclose(f.compute(_bars(trades.assign(token_amount=7.0))), 0.0)
    assert np.allclose(f.compute(_bars(trades.assign(side="BUY"))), 0.0)


def test_zero_after_an_idle_window():
    df = _bars()
    idle = df["n_trades"].rolling(24).sum() == 0
    assert idle.sum() >= 5
    assert (TakerSizeSkew().compute(df)[idle] == 0.0).all()


def test_sign_and_yes_no_symmetry():
    trades, f = _trades(), TakerSizeSkew()
    big_buys = trades.assign(token_amount=np.where(trades["side"] == "BUY", 100.0, 1.0))
    assert (f.compute(_bars(big_buys)).iloc[24:90] > 0.5).all()
    flipped = trades.assign(side=trades["side"].map({"BUY": "SELL", "SELL": "BUY"}))
    assert np.allclose(f.compute(_bars(flipped)), -f.compute(_bars(trades)))


def test_bar_columns():
    trades = _trades()
    bars = _bars(trades)
    sign = pd.Series(np.where(trades["side"] == "BUY", 1.0, -1.0))
    hour = trades["datetime"].dt.floor("1h")
    for col, want in (("taker_net_trades", sign),
                      ("taker_net_tokens", sign * trades["token_amount"])):
        want = want.groupby(hour).sum()
        assert np.allclose(bars[col].loc[want.index], want)
        assert (bars[col].drop(want.index) == 0.0).all()


def test_missing_or_invalid_side_is_an_error_not_a_zero():
    trades = _trades()
    bars = _bars(trades.drop(columns="side"))
    assert bars[["taker_net_tokens", "taker_net_trades"]].isna().all(axis=None)
    with pytest.raises(ValueError, match="taker side"):
        TakerSizeSkew().compute(bars)
    with pytest.raises(ValueError, match="BUY or SELL"):
        _bars(trades.assign(side="buy"))


def test_apply_equals_full_history_and_keeps_input():
    df, f = _bars(), get(NAME)
    before = df.copy()
    for end in (32, 55, 56, 120, 200):
        hist = df.iloc[:end]
        got = f.apply(hist.tail(32).copy(), hist)[NAME]
        assert got.dtype == np.float32
        assert np.allclose(got, f.compute(hist).tail(32), atol=1e-6)
    pd.testing.assert_frame_equal(df, before)


def test_no_state_crosses_markets():
    a, b, f = _bars(seed=1), _bars(seed=2), get(NAME)
    alone = f.compute(b)
    f.compute(a)
    pd.testing.assert_series_equal(f.compute(b), alone)


def test_env_pairs_feature_with_the_return_after_the_action():
    df = _bars()
    feature = TakerSizeSkew().compute(df).to_numpy()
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


def test_side_travels_from_parquet_to_the_observation(tmp_path):
    trades = _trades().assign(market_id="7")
    end = trades["datetime"].iloc[-1]
    trades.to_parquet(tmp_path / "q.parquet")
    pd.DataFrame({"market_id": ["7"], "question": ["?"], "end_date": [end], "closed": [True],
                  "outcome_prices": ['["1", "0"]']}).to_parquet(tmp_path / "m.parquet")
    cfg = EnvConfig(extra_features=(NAME,))
    loader = MarketLoader(tmp_path / "m.parquet", tmp_path / "q.parquet")
    env = PolymarketDirectionalEnv(cfg, HistoricalFeed(loader, cfg))
    obs, _ = env.reset(seed=0, options={"market_id": "7"})
    want = TakerSizeSkew().compute(build_bars(trades, "1h", end)).iloc[:32]
    assert np.allclose(obs["window"][:, -1], want, atol=1e-6)
    env.close()


def test_gymnasium_api():
    env = _env(_bars(), half_spread=0.01, fill_idle_bars=False)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs["window"].shape == (32, 8)
    assert obs["window"].dtype == np.float32
    assert env.observation_space.contains(obs)
    assert env.observation_space.contains(env.step(2)[0])
