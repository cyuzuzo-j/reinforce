"""Tests for ``open_position_gain`` and the bar columns it reads."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.features import available, get
from polymarket_gym.features.open_position_gain import OpenPositionGain
from polymarket_gym.feed import HistoricalFeed
from polymarket_gym.open_positions import position_columns

NAME = "open_position_gain"
START = pd.Timestamp("2026-01-01", tz="UTC")
END = START + pd.Timedelta("9D")
HOUR = pd.Timedelta("1h")
CUTS = [0, 1, 23, 24, 47, 60, 105, 150, 190]


def _trades(seed: int = 0, n: int = 1500) -> pd.DataFrame:
    """200 hours of trades among 40 wallets, with a long idle gap."""
    rng = np.random.default_rng(seed)
    seconds = np.sort(rng.integers(0, 200 * 3600, n))
    trades = pd.DataFrame({
        "datetime": START + pd.to_timedelta(seconds, "s"),
        "price": np.clip(0.5 + np.cumsum(rng.normal(0, 0.005, n)), 0.02, 0.98),
        "usd_amount": rng.uniform(1, 50, n), "token_amount": rng.lognormal(3, 1.5, n),
        "side": rng.choice(["BUY", "SELL"], n), "maker_id": rng.integers(0, 40, n),
        "taker_id": rng.integers(0, 40, n)})
    hour = seconds // 3600
    return trades[(hour < 100) | (hour >= 130)].reset_index(drop=True)


def _small(rows: list[tuple]) -> pd.DataFrame:
    """Trades as (hour, price, tokens, side, maker, taker)."""
    df = pd.DataFrame(rows, columns=["hour", "price", "token_amount", "side", "maker_id",
                                     "taker_id"])
    return df.assign(datetime=START + pd.to_timedelta(df["hour"], "h"), usd_amount=1.0)


def _bars(trades: pd.DataFrame | None = None, end: pd.Timestamp = END) -> pd.DataFrame:
    trades = _trades() if trades is None else trades
    bars = build_bars(trades, "1h", end)
    return bars.join(position_columns(bars.index, "1h", trades, end))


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
    assert OpenPositionGain().compute(df).abs().max() > 0.05  # the check is not vacuous
    assert not _leaks(OpenPositionGain().compute, df)


def test_perturbation_test_catches_planted_leaks():
    f, df = OpenPositionGain(), _bars()
    assert _leaks(_future_return, df)
    assert _leaks(lambda d: f.compute(d) + 0.01 * _future_return(d), df)
    assert _leaks(lambda d: f.compute(d.shift(-1).fillna(0.0)), df)


def _raw_trade_leak(columns) -> bool:
    """Remove or rewrite all trades after bar t and compare the feature up to t."""
    def compute(trades):
        bars = build_bars(trades, "1h", END)
        return OpenPositionGain().compute(bars.join(columns(bars.index, trades)))

    trades = _trades()
    full = compute(trades)
    for t in CUTS:
        past = trades["datetime"] < full.index[t] + HOUR
        changed = trades.copy()
        changed.loc[~past, ["side", "taker_id", "price", "token_amount"]] = ["BUY", 3, 0.9, 5e3]
        for other in (trades[past], changed):
            got = compute(other)
            known = full.index[: t + 1].intersection(got.index)  # bars end at the last trade
            assert len(known) > 0
            if not np.allclose(got[known], full[known], rtol=0, atol=1e-10):
                return True
    return False


def test_later_trades_never_change_a_value():
    assert not _raw_trade_leak(lambda index, tr: position_columns(index, "1h", tr, END))


def test_raw_trade_check_catches_positions_of_the_next_bar():
    def leaky(index, trades):
        early = trades.assign(datetime=(trades["datetime"] - HOUR).clip(lower=index[0]))
        return position_columns(index, "1h", early, END)

    assert _raw_trade_leak(leaky)


def test_raw_trade_check_catches_entry_prices_of_the_whole_sample():
    def leaky(index, trades):
        out = position_columns(index, "1h", trades, END)
        final = out["open_cost"].iloc[-1] / out["open_tokens"].iloc[-1]
        return out.assign(open_cost=out["open_tokens"] * final)

    assert _raw_trade_leak(leaky)


def test_matches_a_wallet_by_wallet_calculation():
    trades = _trades()
    bars = _bars(trades)
    out = OpenPositionGain().compute(bars)
    for t in (0, 1, 24, 60, 99, 110, 199):
        seen = trades[trades["datetime"] < bars.index[t] + HOUR]
        books: dict[int, list] = {}
        for r in seen.itertuples():
            taker = 1 if r.side == "BUY" else -1
            for wallet, sign in ((r.taker_id, taker), (r.maker_id, -taker)):
                book = books.setdefault(wallet, [0.0, 0.0, 0.0, 0.0])
                side = 0 if sign > 0 else 2
                book[side] += r.token_amount
                book[side + 1] += r.token_amount * r.price
        held = cost = 0.0
        for buy, buy_usd, sold, sold_usd in books.values():
            net = buy - sold
            held += abs(net)
            if abs(net) > 1e-9:
                cost += abs(net) * (buy_usd / buy if net > 0 else sold_usd / sold)
        want = (bars["close"].iloc[t] * held - cost) / (held + 200)
        assert out.iloc[t] == pytest.approx(want, abs=1e-7)


def test_hand_worked_example():
    trades = _small([(0, 0.40, 1000, "BUY", 1, 2),    # 2 long, 1 short, both at 0.40
                     (1, 0.60, 1000, "SELL", 3, 2),   # 2 closes; 3 is long at 0.60
                     (4, 0.70, 1000, "BUY", 3, 1)])   # 3 sells to 1: everyone is flat
    bars = _bars(trades)
    assert np.allclose(bars["open_tokens"], [2000, 2000, 2000, 2000, 0])
    out = OpenPositionGain().compute(bars)
    # Bar 1: 1000 short at 0.40 and 1000 long at 0.60 against a close of 0.60.
    assert np.allclose(out, [0.0, 200 / 2200, 200 / 2200, 200 / 2200, 0.0])


def test_sign_and_yes_no_symmetry():
    rising = _small([(h, 0.3 + 0.01 * h, 500, "BUY", 100 + h, h) for h in range(40)])
    assert (OpenPositionGain().compute(_bars(rising)).iloc[1:] > 0).all()
    trades = _trades()
    mirrored = trades.assign(price=1 - trades["price"],
                             side=trades["side"].map({"BUY": "SELL", "SELL": "BUY"}))
    a, b = (OpenPositionGain().compute(_bars(x)) for x in (trades, mirrored))
    assert np.allclose(a, -b)


def test_order_within_a_bar_does_not_matter():
    trades = _trades()
    shuffled = trades.assign(datetime=trades["datetime"].dt.floor("1h")).iloc[::-1]
    got = position_columns(_bars(trades).index, "1h", shuffled, END)
    assert np.allclose(got, _bars(trades)[got.columns])


def test_trades_after_the_scheduled_end_are_ignored():
    end = START + pd.Timedelta("80h30min")
    trades = _trades()
    kept = _bars(trades[trades["datetime"] <= end], end)
    pd.testing.assert_frame_equal(_bars(trades, end), kept)


def test_missing_wallets_are_an_error_not_a_zero():
    trades = _trades()
    for column in ("side", "maker_id", "taker_id"):
        with pytest.raises(ValueError, match="lack open positions"):
            OpenPositionGain().compute(_bars(trades.drop(columns=column)))
    with pytest.raises(ValueError, match="BUY or SELL"):
        _bars(trades.assign(side="buy"))


def test_apply_equals_full_history_and_keeps_input():
    df, f = _bars(), get(NAME)
    before = df.copy()
    for end in (32, 55, 120, 200):
        hist = df.iloc[:end]
        got = f.apply(hist.tail(32).copy(), hist)[NAME]
        assert got.dtype == np.float32
        assert np.allclose(got, f.compute(hist).tail(32), atol=1e-6)
    pd.testing.assert_frame_equal(df, before)


@pytest.fixture
def position_env(tmp_path):
    """Two markets that share wallet codes, read from parquet like the real sample."""
    frames = {"7": _trades(0), "8": _trades(1)}
    pd.concat([x.assign(market_id=m) for m, x in frames.items()]).to_parquet(
        tmp_path / "quant.parquet", index=False)
    pd.DataFrame({"market_id": ["7", "8"], "question": "?", "end_date": END, "closed": True,
                  "outcome_prices": ["[1, 0]", "[0, 1]"]}).to_parquet(tmp_path / "markets.parquet")
    cfg = EnvConfig(initial_cash=1.0, extra_features=(NAME,), half_spread=0.005,
                    fill_idle_bars=False)
    loader = MarketLoader(tmp_path / "markets.parquet", tmp_path / "quant.parquet")
    env = PolymarketDirectionalEnv(cfg, HistoricalFeed(loader, cfg))
    yield env
    env.close()


@pytest.mark.parametrize(("market", "seed"), [("7", 0), ("8", 1)])
def test_env_pairs_feature_with_the_return_after_the_action(position_env, market, seed):
    """Also shows that no state crosses from the market played before."""
    bars = _bars(_trades(seed))
    feature = OpenPositionGain().compute(bars).to_numpy()
    position_env.reset(options={"market_id": "8" if market == "7" else "7"})
    obs, _ = position_env.reset(seed=0, options={"market_id": market})
    last = position_env.cfg.lookback - 1  # newest bar visible at reset
    assert np.allclose(obs["window"][:, -1], feature[:32], atol=1e-6)
    for t in range(last, last + 20):
        assert obs["window"][-1, -1] == pytest.approx(feature[t], abs=1e-6)
        obs, reward, _, _, info = position_env.step(2)
        nxt = bars.iloc[t + 1]
        assert info["bar_open"] == nxt["open"]
        if t == last:  # the first buy fills at the next open and is marked at its close
            assert nxt["n_trades"] > 0
            paid = (nxt["open"] + 0.005) * (1 + position_env.cfg.fee_rate)
            assert reward == pytest.approx(nxt["close"] / paid - 1)


def test_gymnasium_api(position_env):
    check_env(position_env, skip_render_check=True)
    obs, _ = position_env.reset(seed=0)
    assert obs["window"].shape == (32, 8)
    assert obs["window"].dtype == np.float32
    assert position_env.observation_space.contains(obs)
    assert position_env.observation_space.contains(position_env.step(2)[0])
