"""Tests for ``taker_imbalance`` and the ``taker_net_tokens`` bar column it reads."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.features import available, get
from polymarket_gym.features.taker_imbalance import TakerImbalance
from polymarket_gym.feed import Bar, HistoricalFeed, InMemoryFeed, MarketMeta

NAME = "taker_imbalance"
CUTS = [0, 1, 22, 23, 24, 60, 150, 238]


def _bars(n: int = 240, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 1 / (1 + np.exp(-np.cumsum(rng.normal(0, 0.1, n))))
    open_ = np.clip(close + rng.normal(0, 0.005, n), 0.001, 0.999)
    vol = rng.uniform(10, 1000, n) * (rng.random(n) > 0.2)
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close),
            "low": np.minimum(open_, close),
            "close": close,
            "volume_usd": vol * close,
            "volume_tokens": vol,
            "n_trades": (vol > 0).astype(int),
            "hl_range": np.abs(open_ - close),
            "rv": 0.0,
            "taker_net_tokens": vol * rng.uniform(-1, 1, n),
        },
        index=pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC", name="ts"),
    )


def _trades(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-01", tz="UTC")
    return pd.DataFrame(
        {
            "datetime": start + pd.to_timedelta(np.sort(rng.integers(0, 200 * 3600, n)), "s"),
            "price": np.clip(0.5 + np.cumsum(rng.normal(0, 0.003, n)), 0.02, 0.98),
            "usd_amount": rng.uniform(1, 50, n),
            "token_amount": rng.uniform(1, 100, n),
            "side": rng.choice(["BUY", "SELL"], n),
        }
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
    assert not _leaks(TakerImbalance().compute, _bars())


def test_perturbation_test_catches_a_planted_leak():
    f = TakerImbalance()
    assert _leaks(_future_return, _bars())
    assert _leaks(lambda d: f.compute(d) + 0.01 * _future_return(d), _bars())

    def peeks_one_bar_ahead(d: pd.DataFrame) -> pd.Series:
        return f.compute(d.assign(taker_net_tokens=d["taker_net_tokens"].shift(-1).fillna(0.0),
                                  volume_tokens=1e4))

    assert _leaks(peeks_one_bar_ahead, _bars())


def test_trades_after_a_bar_never_change_it():
    """The same check on raw trades, so the new bar column is covered too."""
    trades = _trades()
    end = trades["datetime"].iloc[-1]
    full = TakerImbalance().compute(build_bars(trades, "1h", end))
    for t in (0, 5, 23, 24, 100, 180):
        cut = full.index[t] + pd.Timedelta("1h")
        past = trades["datetime"] < cut
        flipped = trades.copy()
        flipped.loc[~past, "side"] = "BUY"
        flipped.loc[~past, "token_amount"] *= 50.0
        for other in (trades[past], flipped):
            got = TakerImbalance().compute(build_bars(other, "1h", end))
            assert np.array_equal(got.iloc[: t + 1], full.iloc[: t + 1])


def test_net_tokens_matches_a_direct_sum():
    trades = _trades()
    bars = build_bars(trades, "1h", trades["datetime"].iloc[-1])
    signed = trades["token_amount"].where(trades["side"] == "BUY", -trades["token_amount"])
    want = signed.groupby(trades["datetime"].dt.floor("1h")).sum()
    got = bars["taker_net_tokens"]
    assert np.allclose(got.loc[want.index], want)
    assert (got.drop(want.index) == 0.0).all()
    assert (got.abs() <= bars["volume_tokens"] + 1e-9).all()


def test_matches_a_direct_loop():
    df, f = _bars(), TakerImbalance()
    out = f.compute(df).to_numpy()
    net, vol = df["taker_net_tokens"].to_numpy(), df["volume_tokens"].to_numpy()
    for t in (0, 1, 22, 23, 24, 100, 239):
        a = max(0, t - 23)
        assert out[t] == pytest.approx(net[a : t + 1].sum() / (vol[a : t + 1].sum() + 200))


def test_neutral_bounded_and_yes_no_symmetric():
    df, f = _bars(), TakerImbalance()
    idle = df.assign(taker_net_tokens=0.0, volume_tokens=0.0)
    assert (f.compute(idle) == 0.0).all()
    one_sided = df.assign(taker_net_tokens=df["volume_tokens"])
    assert f.compute(one_sided).between(0.0, 1.0).all()
    mirrored = df.assign(taker_net_tokens=-df["taker_net_tokens"])
    assert np.allclose(f.compute(mirrored), -f.compute(df))


def test_missing_or_invalid_side_is_an_error_not_a_zero():
    trades = _trades()
    end = trades["datetime"].iloc[-1]
    bars = build_bars(trades.drop(columns="side"), "1h", end)
    assert bars["taker_net_tokens"].isna().all()
    with pytest.raises(ValueError, match="taker side"):
        TakerImbalance().compute(bars)
    with pytest.raises(ValueError, match="BUY or SELL"):
        build_bars(trades.assign(side="buy"), "1h", end)


def test_apply_equals_full_history_and_keeps_input():
    df, f = _bars(), get(NAME)
    before = df.copy()
    for end in (32, 55, 56, 100, 240):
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
    feature = TakerImbalance().compute(df).to_numpy()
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
    want = TakerImbalance().compute(build_bars(trades, "1h", end)).iloc[:32]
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
