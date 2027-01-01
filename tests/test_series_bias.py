"""Tests for ``series_bias``: the per-market bias and the feature built on it."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.features import available, get
from polymarket_gym.features.series_bias import SeriesBias
from polymarket_gym.feed import HistoricalFeed
from polymarket_gym.series_bias import LISTING, PRIOR, WINDOW, series_bias, series_key

NAME = "series_bias"
START = pd.Timestamp("2026-01-01", tz="UTC")
HOUR = pd.Timedelta("1h")
DAY = pd.Timedelta("1D")
CUTS = [0, 1, 23, 31, 32, 60, 105, 150, 190]


# --- series keys ------------------------------------------------------------

def test_series_key_ignores_dates_and_numbers():
    titles = pd.Series(["Bitcoin above $58,000 on July 20?", "Bitcoin above $1.2m on May 3rd?",
                        "Ethereum above $58,000 on July 20?", "Elon Musk # of tweets Sept 1 - 8, 2026"])
    keys = series_key(titles)
    assert keys[0] == keys[1] == "bitcoin above # on @ #"
    assert keys[2] != keys[0]
    assert keys[3] == "elon musk # of tweets @ # # #"
    with pytest.raises(AssertionError, match="without a title"):
        series_key(pd.Series([None, "x"]))


# --- bias of earlier events ---------------------------------------------------

def _world(seed: int = 0, n_events: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two series with one event every 3 days. Three markets per event, each living 5 days."""
    rng = np.random.default_rng(seed)
    markets, hours = [], []
    for k in range(n_events * 2):
        created = START + (k // 2) * 3 * DAY + pd.Timedelta("10min")
        for j in range(3):
            mid = str(len(markets))
            markets.append((mid, f"e{k}", f"s{k % 2}", created, created + 5 * DAY))
            path = np.clip(0.4 + np.cumsum(rng.normal(0, 0.02, 125)), 0.05, 0.95)
            path[-4:] = float(rng.random() < 0.4) * 0.98 + 0.01  # traded as decided
            hours += [(mid, created.floor("1h") + i * HOUR, p, 3) for i, p in enumerate(path)]
    cols = ["market_id", "event_id", "series", "created_at", "end_date"]
    return (pd.DataFrame(markets, columns=cols),
            pd.DataFrame(hours, columns=["market_id", "hour", "close", "n_trades"]))


def _expected(target: pd.Series, markets: pd.DataFrame, hourly: pd.DataFrame) -> float:
    """The formula of the plan, one earlier market at a time."""
    cut, miss, var = target["created_at"].floor("1h"), 0.0, 0.0
    for m in markets.itertuples():
        own = hourly[hourly["market_id"] == m.market_id]
        first = own["hour"].min()
        early = own[own["hour"] < first + LISTING]
        if (m.series != target["series"] or m.event_id == target["event_id"]
                or not cut - WINDOW <= m.end_date < cut or first + LISTING > cut
                or early["n_trades"].sum() < 20):
            continue
        last = own[own["hour"] + HOUR <= cut]["close"].iloc[-1]
        if 0.05 < last < 0.95:
            continue
        p = early["close"].iloc[-1]
        miss, var = miss + last - p, var + p * (1 - p)
    return miss / (var + PRIOR)


def test_bias_matches_a_market_by_market_calculation():
    markets, hourly = _world(n_events=45)  # 135 days, so the 90-day window matters
    out = series_bias(markets, markets, hourly)
    for i in (0, 10, 100, 200, len(markets) - 1):
        assert out["listing_bias"].iloc[i] == pytest.approx(_expected(markets.iloc[i], markets, hourly))
    assert out["listing_bias"].abs().max() > 0.02  # the check is not vacuous


def test_hand_worked_example():
    markets = pd.DataFrame({
        "market_id": ["a", "b", "c"], "event_id": ["e1", "e2", "e3"], "series": "s",
        "created_at": [START, START, START + 10 * DAY],
        "end_date": [START + 3 * DAY, START + 4 * DAY, START + 15 * DAY]})
    rows = [("a", 0, 0.50, 30), ("a", 70, 0.99, 1), ("b", 0, 0.20, 30), ("b", 90, 0.01, 1),
            ("c", 240, 0.5, 30)]
    hourly = pd.DataFrame([(m, START + h * HOUR, p, n) for m, h, p, n in rows],
                          columns=["market_id", "hour", "close", "n_trades"])
    out = series_bias(markets, markets, hourly)
    want = ((0.99 - 0.50) + (0.01 - 0.20)) / (0.25 + 0.16 + PRIOR)
    assert np.allclose(out["listing_bias"], [0.0, 0.0, want])
    assert out["n_prior_events"].tolist() == [0, 0, 2]


def _bias_leak(compute) -> bool:
    """Rewrite or remove all trades and market facts after a cutoff; earlier rows must hold."""
    markets, hourly = _world()
    full = compute(markets, hourly)["listing_bias"]
    for cut in markets["created_at"].unique()[[3, 8, 15, 22, 28]]:
        cut = pd.Timestamp(cut)
        past = hourly["hour"] + HOUR <= cut
        changed = hourly.copy()
        changed.loc[~past, "close"] = 1 - changed.loc[~past, "close"] ** 2
        known = markets["created_at"] <= cut
        for other in (hourly[past], changed):
            got = compute(markets[known], other)["listing_bias"]
            if not np.allclose(got, full[known], rtol=0, atol=1e-12):
                return True
    return False


def test_trades_after_listing_never_change_the_bias():
    assert not _bias_leak(lambda m, h: series_bias(m, m, h))


def test_bias_check_catches_planted_leaks():
    def final_price(m, h):  # counts events still trading, at the price they end with
        by = h.groupby("market_id")
        late = h["hour"] >= by["hour"].transform("min") + LISTING
        final = h.assign(close=h["close"].mask(late, by["close"].transform("last")))
        return series_bias(m, m.assign(end_date=m["created_at"]), final)

    def late_cutoff(m, h):  # reads three days past the cutoff
        return series_bias(m.assign(created_at=m["created_at"] + 3 * DAY), m, h)

    def own_return(m, h):  # adds the target's own future price change
        end = h.groupby("market_id")["close"].agg(lambda x: x.iloc[-1] - x.iloc[0])
        out = series_bias(m, m, h)
        return out.assign(listing_bias=out["listing_bias"]
                          + m["market_id"].map(end).fillna(0.0).to_numpy())

    assert _bias_leak(final_price)
    assert _bias_leak(late_cutoff)
    assert _bias_leak(own_return)


def test_own_event_undecided_and_thin_markets_do_not_count():
    markets, hourly = _world()
    target = markets.iloc[[-1]]
    base = series_bias(target, markets, hourly)
    own = markets.loc[markets["event_id"] == target["event_id"].iloc[0], "market_id"]
    scrambled = hourly.assign(close=hourly["close"].where(~hourly["market_id"].isin(own), 0.5))
    pd.testing.assert_frame_equal(series_bias(target, markets, scrambled), base)
    for bad in (hourly.assign(close=hourly["close"].clip(0.06, 0.94)),
                hourly.assign(n_trades=0)):
        assert series_bias(target, markets, bad)["listing_bias"].tolist() == [0.0]


# --- the feature ----------------------------------------------------------------

def _trades(seed: int = 0, n: int = 1500) -> pd.DataFrame:
    """200 hours of trades with a long idle gap."""
    rng = np.random.default_rng(seed)
    seconds = np.sort(rng.integers(0, 200 * 3600, n))
    trades = pd.DataFrame({
        "datetime": START + pd.to_timedelta(seconds, "s"),
        "price": np.clip(0.5 + np.cumsum(rng.normal(0, 0.01, n)), 0.02, 0.98),
        "usd_amount": rng.uniform(1, 50, n), "token_amount": rng.lognormal(3, 1.5, n)})
    hour = seconds // 3600
    return trades[(hour < 100) | (hour >= 130)].reset_index(drop=True)


def _bars(seed: int = 0, bias: float = -0.3) -> pd.DataFrame:
    return build_bars(_trades(seed), "1h", START + 9 * DAY).assign(listing_bias=bias)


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


def test_perturbing_future_bars_changes_nothing():
    df, f = _bars(), SeriesBias()
    assert len(df) == 200
    assert f.compute(df).std() > 1e-3  # the check is not vacuous
    assert not _leaks(f.compute, df)


def test_bar_check_catches_planted_leaks():
    df, f = _bars(), SeriesBias()
    assert _leaks(_future_return, df)
    assert _leaks(lambda d: f.compute(d) + 0.01 * _future_return(d), df)
    assert _leaks(lambda d: f.compute(d.shift(-1).ffill()), df)


def test_value_sign_and_yes_no_symmetry():
    df, f = _bars(bias=0.2), SeriesBias()
    assert np.allclose(f.compute(df), 0.2 * df["close"] * (1 - df["close"]))
    assert (f.compute(df) > 0).all()
    mirrored = df.assign(close=1 - df["close"], listing_bias=-0.2)
    assert np.allclose(f.compute(mirrored), -f.compute(df))
    assert (f.compute(df.assign(listing_bias=0.0)) == 0).all()


def test_missing_series_data_is_an_error_not_a_zero():
    with pytest.raises(ValueError, match="lack a series bias"):
        SeriesBias().compute(_bars(bias=np.nan))


def test_apply_equals_full_history_and_keeps_input():
    df, f = _bars(), get(NAME)
    assert NAME in available()
    before = df.copy()
    for end in (32, 55, 120, 200):
        hist = df.iloc[:end]
        got = f.apply(hist.tail(32), hist)[NAME]
        assert got.dtype == np.float32
        assert np.allclose(got, f.compute(hist).tail(32), atol=1e-6)
    pd.testing.assert_frame_equal(df, before)


# --- the environment ----------------------------------------------------------

@pytest.fixture
def series_env(tmp_path):
    """Two markets with opposite biases, read from parquet like the real sample."""
    pd.concat([_trades(s).assign(market_id=m) for s, m in enumerate("78")]).to_parquet(
        tmp_path / "quant.parquet", index=False)
    pd.DataFrame({"market_id": ["7", "8"], "question": "?", "end_date": START + 9 * DAY,
                  "closed": True, "outcome_prices": ["[1, 0]", "[0, 1]"],
                  "listing_bias": [-0.3, 0.2]}).to_parquet(tmp_path / "markets.parquet")
    cfg = EnvConfig(initial_cash=1.0, extra_features=(NAME,), half_spread=0.005,
                    fill_idle_bars=False)
    loader = MarketLoader(tmp_path / "markets.parquet", tmp_path / "quant.parquet")
    env = PolymarketDirectionalEnv(cfg, HistoricalFeed(loader, cfg))
    yield env
    env.close()


@pytest.mark.parametrize(("market", "seed", "bias"), [("7", 0, -0.3), ("8", 1, 0.2)])
def test_env_pairs_feature_with_the_return_after_the_action(series_env, market, seed, bias):
    """Also shows that no state crosses from the market played before."""
    bars = _bars(seed, bias)
    feature = SeriesBias().compute(bars).to_numpy()
    series_env.reset(options={"market_id": "8" if market == "7" else "7"})
    obs, _ = series_env.reset(seed=0, options={"market_id": market})
    last = series_env.cfg.lookback - 1  # newest bar visible at reset
    assert np.allclose(obs["window"][:, -1], feature[:32], atol=1e-6)
    for t in range(last, last + 20):
        assert obs["window"][-1, -1] == pytest.approx(feature[t], abs=1e-6)
        obs, reward, _, _, info = series_env.step(2)
        nxt = bars.iloc[t + 1]
        assert info["bar_open"] == nxt["open"]
        if t == last:  # the first buy fills at the next open and is marked at its close
            assert nxt["n_trades"] > 0
            paid = (nxt["open"] + 0.005) * (1 + series_env.cfg.fee_rate)
            assert reward == pytest.approx(nxt["close"] / paid - 1)


def test_gymnasium_api(series_env):
    check_env(series_env, skip_render_check=True)
    obs, _ = series_env.reset(seed=0)
    assert obs["window"].shape == (32, 8)
    assert obs["window"].dtype == np.float32
    assert series_env.observation_space.contains(obs)
    assert series_env.observation_space.contains(series_env.step(2)[0])
