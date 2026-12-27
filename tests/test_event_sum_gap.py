"""Tests for ``event_sum_gap`` and for the sibling quotes it reads."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.event_book import event_columns
from polymarket_gym.features import available
from polymarket_gym.features.event_sum_gap import EventSumGap
from polymarket_gym.feed import HistoricalFeed

NAME = "event_sum_gap"
START = pd.Timestamp("2026-01-01", tz="UTC")
END = START + pd.Timedelta("9D")
CUTS = [0, 1, 31, 60, 120, 190]


def _trades(seed: int, n: int = 600, level: float = 0.33) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    seconds = np.sort(rng.integers(0, 200 * 3600, n))
    return pd.DataFrame({
        "datetime": START + pd.to_timedelta(seconds, "s"),
        "price": np.clip(level + np.cumsum(rng.normal(0, 0.01, n)), 0.02, 0.98),
        "usd_amount": rng.uniform(1, 50, n), "token_amount": rng.uniform(1, 50, n)})


def _siblings() -> list[tuple[pd.Timestamp, pd.DataFrame]]:
    late = START + pd.Timedelta("50h")  # listed, and first traded, two days after the rest
    third = _trades(3, level=0.1)
    return [(START, _trades(2)), (late, third[third["datetime"] > late])]


def _bars(own: pd.DataFrame | None = None, siblings: list | None = None) -> pd.DataFrame:
    own = _trades(1) if own is None else own
    bars = build_bars(own, "1h", END)
    return bars.join(event_columns(
        bars.index, "1h", own, _siblings() if siblings is None else siblings))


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
    assert len(df) == 199  # the first trade falls in the second hour
    assert EventSumGap().compute(df).abs().max() > 0.01  # the check below is not vacuous
    assert not _leaks(EventSumGap().compute, df)


def test_perturbation_test_catches_planted_leaks():
    f, df = EventSumGap(), _bars()
    assert _leaks(_future_return, df)
    assert _leaks(lambda d: f.compute(d) + 0.01 * _future_return(d), df)
    assert _leaks(lambda d: f.compute(d.shift(-1).ffill()), df)


def _bars_changed_after(cut: pd.Timestamp, price: float | None) -> pd.DataFrame:
    """Bars when the own and sibling trades from ``cut`` on are repriced, or removed."""
    def change(trades: pd.DataFrame) -> pd.DataFrame:
        past = trades["datetime"] < cut
        if price is None:
            return trades[past]
        return trades.assign(price=np.where(past, trades["price"], price))

    return _bars(change(_trades(1)), [(c, change(t)) for c, t in _siblings()])


def test_later_trades_of_any_market_never_change_a_value():
    full = EventSumGap().compute(_bars())
    for t in (5, 40, 90, 180):
        cut = full.index[t] + pd.Timedelta("1h")
        for price in (None, 0.99):
            got = EventSumGap().compute(_bars_changed_after(cut, price))
            assert np.array_equal(got.iloc[: t + 1], full.iloc[: t + 1])


def test_raw_trade_check_catches_sibling_quotes_from_the_next_bar():
    """The same check must fail if sibling quotes are read one bar too late."""
    def leaky(own, siblings):
        bars = build_bars(own, "1h", END)
        ahead = event_columns(bars.index + pd.Timedelta("1h"), "1h", own, siblings)
        return EventSumGap().compute(bars.join(ahead.set_index(bars.index)))

    t = 90
    cut = START + pd.Timedelta(hours=t + 1)
    moved = [(c, x.assign(price=np.where(x["datetime"] < cut, x["price"], 0.99)))
             for c, x in _siblings()]
    a, b = leaky(_trades(1), _siblings()), leaky(_trades(1), moved)
    assert not np.array_equal(a.iloc[: t + 1], b.iloc[: t + 1])


def test_unborn_sibling_is_unknown_but_not_counted():
    bars = _bars()
    before = bars.index + pd.Timedelta("1h") <= START + pd.Timedelta("50h")
    alone = _bars(siblings=_siblings()[:1])
    pd.testing.assert_frame_equal(bars[before], alone[before])
    assert (bars["event_sum_others"] > alone["event_sum_others"])[60:].all()


def test_known_values():
    df = pd.DataFrame({"close": [0.3, 0.3, 0.3, 0.9], "event_sum_others": [0.6, 0.6, np.nan, 0.9],
                       "event_age": [0.0, 24.0, np.inf, 0.0]})
    assert np.allclose(EventSumGap().compute(df), [0.1, 0.05, 0.0, -0.5])


def test_missing_event_information_is_an_error():
    df = _bars()
    with pytest.raises(ValueError, match="no event information"):
        EventSumGap().compute(df.assign(event_age=np.nan))
    lonely = event_columns(df.index, "1h", _trades(1), [])  # known not to have siblings
    assert (EventSumGap().compute(df.assign(**lonely)) == 0.0).all()


@pytest.fixture
def event_env(tmp_path):
    ids = ["1", "2", "3", "9"]  # market 9 belongs to another event and must be ignored
    trades = pd.concat([_trades(i, level=lv).assign(market_id=m) for i, (m, lv) in
                        enumerate(zip(ids, (0.33, 0.4, 0.2, 0.9), strict=True), start=1)])
    trades.to_parquet(tmp_path / "quant.parquet", index=False)
    pd.DataFrame({
        "market_id": ids, "question": "q", "event_id": ["e", "e", "e", "f"], "neg_risk": 1,
        "created_at": START, "end_date": END, "closed": True,
        "outcome_prices": ["[1, 0]", "[0, 1]", "[0, 1]", "[1, 0]"],
        "tradable": [True, False, False, False]}).to_parquet(tmp_path / "markets.parquet")
    cfg = EnvConfig(initial_cash=1.0, extra_features=(NAME,))
    loader = MarketLoader(tmp_path / "markets.parquet", tmp_path / "quant.parquet")
    env = PolymarketDirectionalEnv(cfg, HistoricalFeed(loader, cfg))
    yield env
    env.close()


def test_env_pairs_feature_with_the_return_after_the_action(event_env):
    bars = _bars(siblings=[(START, _trades(2, level=0.4)), (START, _trades(3, level=0.2))])
    feature = EventSumGap().compute(bars).to_numpy()
    assert event_env.feed.eligible_market_ids() == ["1"]
    obs, _ = event_env.reset(seed=0)
    last = event_env.cfg.lookback - 1  # newest bar visible at reset
    for t in range(last, last + 20):
        assert obs["window"][-1, -1] == pytest.approx(feature[t], abs=1e-6)
        assert obs["window"][-1, 0] == np.float32(bars["close"].iloc[t])
        obs, reward, _, _, info = event_env.step(2)
        assert info["bar_open"] == bars["open"].iloc[t + 1]
        if t == last:  # the first buy fills at the next open and is marked at its close
            nxt = bars.iloc[t + 1]
            want = nxt["close"] / (nxt["open"] * (1 + event_env.cfg.fee_rate)) - 1
            assert reward == pytest.approx(want)


def test_gymnasium_api(event_env):
    check_env(event_env, skip_render_check=True)
    obs, _ = event_env.reset(seed=0)
    assert obs["window"].shape == (32, 8)
    assert obs["window"].dtype == np.float32
    assert event_env.observation_space.contains(obs)
    assert event_env.observation_space.contains(event_env.step(2)[0])
