"""Tests for ``sibling_catchup`` and the ``event_move`` column it reads."""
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
from polymarket_gym.features.sibling_catchup import SiblingCatchup
from polymarket_gym.feed import HistoricalFeed

NAME = "sibling_catchup"
START = pd.Timestamp("2026-01-01", tz="UTC")
END = START + pd.Timedelta("9D")
HOUR = pd.Timedelta("1h")
CUTS = [0, 1, 31, 60, 120, 190]


def _trades(seed: int, n: int = 600, level: float = 0.33) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    seconds = np.sort(rng.integers(0, 200 * 3600, n))
    return pd.DataFrame({
        "datetime": START + pd.to_timedelta(seconds, "s"),
        "price": np.clip(level + np.cumsum(rng.normal(0, 0.01, n)), 0.02, 0.98),
        "usd_amount": rng.uniform(1, 50, n), "token_amount": rng.uniform(1, 50, n)})


def _own() -> pd.DataFrame:
    return _trades(1, n=150)  # often idle, so siblings move between its trades


def _siblings() -> list[tuple[pd.Timestamp, pd.DataFrame]]:
    late = START + pd.Timedelta("50h")
    third = _trades(3, level=0.1)
    return [(START, _trades(2)), (late, third[third["datetime"] > late])]


def _bars(own: pd.DataFrame | None = None, siblings: list | None = None) -> pd.DataFrame:
    own = _own() if own is None else own
    bars = build_bars(own, "1h", END)
    return bars.join(event_columns(
        bars.index, "1h", own, _siblings() if siblings is None else siblings))


def _leaks(compute, df: pd.DataFrame) -> bool:
    """True if replacing or removing rows after t changes any value up to t."""
    full = np.asarray(compute(df))
    for t in CUTS:
        shocked = df.astype(float)
        shocked.iloc[t + 1 :] = shocked.iloc[t + 1 :].to_numpy()[::-1] * 0.5 + 0.01
        for other in (shocked, df.iloc[: t + 1]):
            if not np.array_equal(full[: t + 1], np.asarray(compute(other))[: t + 1]):
                return True
    return False


def _future_return(df: pd.DataFrame) -> pd.Series:
    """Price change earned by an order placed after bar t: next open to next close."""
    return (df["close"].shift(-1) - df["open"].shift(-1)).fillna(0.0)


def _changed_after(cut: pd.Timestamp, price: float | None, trades: pd.DataFrame) -> pd.DataFrame:
    """Reprice the trades from ``cut`` on, or remove them if ``price`` is None."""
    past = trades["datetime"] < cut
    if price is None:
        return trades[past]
    return trades.assign(price=np.where(past, trades["price"], price))


def test_registered():
    assert NAME in available()


def test_known_values():
    def quotes(*rows):
        return pd.DataFrame({"datetime": [START + pd.Timedelta(minutes=m) for m, _ in rows],
                             "price": [p for _, p in rows]})
    own = quotes((10, 0.3), (130, 0.4))  # trades in bars 0 and 2
    first = quotes((5, 0.5), (20, 0.45), (70, 0.40), (150, 0.6))
    late = quotes((30, 0.2), (100, 0.3), (140, 0.25))  # unknown at the own trade in minute 10
    got = event_columns(pd.date_range(START, periods=3, freq="h"), "1h", own,
                        [(START, first), (START, late)])["event_move"]
    # Bar 2: first moved 0.40 -> 0.60 and late 0.30 -> 0.25 after the trade in minute 130.
    assert np.allclose(got, [-0.05, -0.10, 0.20 - 0.05])
    df = pd.DataFrame({"event_move": [-0.05, 0.0, 0.9]})
    assert np.allclose(SiblingCatchup().compute(df), [0.05, 0.0, -0.5])


def test_perturbing_the_future_changes_nothing():
    df = _bars()
    assert SiblingCatchup().compute(df).abs().max() > 0.01  # the check is not vacuous
    assert not _leaks(SiblingCatchup().compute, df)


def test_perturbation_test_catches_planted_leaks():
    f, df = SiblingCatchup(), _bars()
    assert _leaks(_future_return, df)
    assert _leaks(lambda d: f.compute(d) + 0.01 * _future_return(d), df)
    assert _leaks(lambda d: f.compute(d.shift(-1).ffill()), df)


@pytest.mark.parametrize("changed", ["own", "siblings", "all"])
def test_later_trades_of_any_market_never_change_a_value(changed):
    full = SiblingCatchup().compute(_bars())
    for t in (5, 40, 90, 180):
        cut = full.index[t] + HOUR
        for price in (None, 0.99):
            own, sib = _own(), _siblings()
            if changed != "siblings":
                own = _changed_after(cut, price, own)
            if changed != "own":
                sib = [(c, _changed_after(cut, price, x)) for c, x in sib]
            got = SiblingCatchup().compute(_bars(own, sib))
            known = full.index[: t + 1].intersection(got.index)  # bars end at the last trade
            assert len(known) > 0
            assert np.array_equal(got[known], full[known])


def test_raw_trade_check_catches_quotes_from_the_next_bar():
    """The same check must fail if the columns are read one bar too late."""
    def leaky(siblings):
        bars = build_bars(_own(), "1h", END)
        ahead = event_columns(bars.index + HOUR, "1h", _own(), siblings)
        return SiblingCatchup().compute(bars.join(ahead.set_index(bars.index)))

    full = leaky(_siblings())
    cut = full.index[90] + HOUR
    moved = leaky([(c, _changed_after(cut, 0.99, x)) for c, x in _siblings()])
    assert not np.array_equal(full.iloc[:91], moved.iloc[:91])


def test_missing_event_information_is_an_error():
    df = _bars()
    with pytest.raises(ValueError, match="no event information"):
        SiblingCatchup().compute(df.assign(event_move=np.nan))
    lonely = event_columns(df.index, "1h", _own(), [])  # known not to have siblings
    assert (SiblingCatchup().compute(df.assign(**lonely)) == 0.0).all()


@pytest.fixture
def event_env(tmp_path):
    ids = ["1", "2", "3", "9"]  # market 9 belongs to another event and must be ignored
    frames = [_own(), _trades(2, level=0.4), _trades(3, level=0.2), _trades(4, level=0.9)]
    pd.concat([x.assign(market_id=m) for m, x in zip(ids, frames, strict=True)]).to_parquet(
        tmp_path / "quant.parquet", index=False)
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
    feature = SiblingCatchup().compute(bars).to_numpy()
    obs, _ = event_env.reset(seed=0)
    last = event_env.cfg.lookback - 1  # newest bar visible at reset
    assert np.abs(feature[last : last + 20]).max() > 0.01
    for t in range(last, last + 20):
        assert obs["window"][-1, -1] == pytest.approx(feature[t], abs=1e-6)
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
