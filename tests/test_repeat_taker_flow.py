"""Tests for ``repeat_taker_flow`` and the wallet columns it reads."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.features import available, get
from polymarket_gym.features.repeat_taker_flow import RepeatTakerFlow
from polymarket_gym.feed import HistoricalFeed
from polymarket_gym.wallet_flow import wallet_columns

NAME = "repeat_taker_flow"
START = pd.Timestamp("2026-01-01", tz="UTC")
END = START + pd.Timedelta("9D")
HOUR = pd.Timedelta("1h")
CUTS = [0, 1, 23, 24, 47, 60, 105, 150, 190]


def _trades(seed: int = 0, n: int = 1500) -> pd.DataFrame:
    """200 hours of trades by 60 wallets, with an idle gap longer than one window."""
    rng = np.random.default_rng(seed)
    seconds = np.sort(rng.integers(0, 200 * 3600, n))
    trades = pd.DataFrame({
        "datetime": START + pd.to_timedelta(seconds, "s"),
        "price": np.clip(0.5 + np.cumsum(rng.normal(0, 0.005, n)), 0.02, 0.98),
        "usd_amount": rng.uniform(1, 50, n), "token_amount": rng.lognormal(3, 1.5, n),
        "side": rng.choice(["BUY", "SELL"], n), "taker": rng.integers(0, 60, n)})
    hour = seconds // 3600
    return trades[(hour < 100) | (hour >= 130)].reset_index(drop=True)


def _bars(trades: pd.DataFrame | None = None, end: pd.Timestamp = END) -> pd.DataFrame:
    trades = _trades() if trades is None else trades
    bars = build_bars(trades, "1h", end)
    return bars.join(wallet_columns(bars.index, "1h", trades, end))


def _by_hand(rows: list[tuple[int, int, float]]) -> pd.DataFrame:
    """Trades from (hour, wallet, signed tokens)."""
    return pd.DataFrame([{
        "datetime": START + h * HOUR + pd.Timedelta("5min"), "price": 0.5, "usd_amount": 1.0,
        "token_amount": abs(x), "side": "BUY" if x > 0 else "SELL", "taker": w}
        for h, w, x in rows])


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


def test_known_values():
    rows = [(0, 1, 10), (0, 2, -5), (1, 1, 20), (1, 2, 7), (2, 3, 100),
            (3, 1, 30), (3, 1, -30), (25, 1, 4), (26, 2, -9), (50, 1, 6)]
    got = wallet_columns(pd.date_range(START, periods=51, freq="h"), "1h", _by_hand(rows), END)
    net, repeat = got["taker_net_tokens"], got["repeat_net_tokens"]
    assert net[[START + h * HOUR for h in (0, 1, 2, 3, 25, 26, 50)]].tolist() == [
        5, 27, 100, 0, 4, -9, 6]
    # Bar 1: wallet 1 repeats its buy, wallet 2 changed side. Bar 3 nets to zero. Bar 25 is 24
    # bars after wallet 1's last net buy. Bars 26 and 50 are 26 and 25 bars late.
    assert repeat[repeat != 0].to_dict() == {START + HOUR: 20.0, START + 25 * HOUR: 4.0}


def test_perturbing_the_future_changes_nothing():
    df = _bars()
    assert len(df) == 200
    assert RepeatTakerFlow().compute(df).abs().max() > 0.05  # the check is not vacuous
    assert not _leaks(RepeatTakerFlow().compute, df)


def test_perturbation_test_catches_planted_leaks():
    f, df = RepeatTakerFlow(), _bars()
    assert _leaks(_future_return, df)
    assert _leaks(lambda d: f.compute(d) + 0.01 * _future_return(d), df)
    assert _leaks(lambda d: f.compute(d.shift(-1).fillna(0.0)), df)


def _raw_trade_leak(columns) -> bool:
    """Remove or rewrite all trades after bar t, wallets included, and compare up to t."""
    def compute(trades):
        bars = build_bars(trades, "1h", END)
        return RepeatTakerFlow().compute(bars.join(columns(bars.index, trades)))

    trades = _trades()
    full = compute(trades)
    for t in CUTS:
        past = trades["datetime"] < full.index[t] + HOUR
        changed = trades.copy()
        changed.loc[~past, ["side", "taker", "token_amount"]] = ["BUY", 7, 5000.0]
        for other in (trades[past], changed):
            got = compute(other)
            known = full.index[: t + 1].intersection(got.index)  # bars end at the last trade
            assert len(known) > 0
            if not np.array_equal(got[known], full[known]):
                return True
    return False


def test_later_trades_never_change_a_value():
    assert not _raw_trade_leak(lambda index, tr: wallet_columns(index, "1h", tr, END))


def test_raw_trade_check_catches_wallets_known_only_later():
    """Counting every trade of a wallet that returns at any time must be caught."""
    def leaky(index, trades):
        good = wallet_columns(index, "1h", trades, END)
        hours = trades["datetime"].dt.floor("1h").groupby(trades["taker"]).transform("nunique")
        ever = trades[(hours > 1) & (trades["taker"] < 20)]
        repeat = wallet_columns(index, "1h", ever, END)["taker_net_tokens"]
        return good.assign(repeat_net_tokens=repeat)

    trades = _trades()
    once = trades[trades["taker"] < 20].drop_duplicates("taker").index
    assert len(once) == 20
    assert _raw_trade_leak(leaky)


def test_matches_a_direct_calculation_from_trades():
    trades = _trades()
    out = RepeatTakerFlow().compute(_bars(trades))
    bar = (trades["datetime"] - START) // HOUR
    signed = np.where(trades["side"] == "BUY", 1, -1) * trades["token_amount"]
    net = signed.groupby([trades["taker"], bar]).sum().to_dict()
    for t in (0, 1, 24, 60, 99, 110, 199):
        flow = sum(x for (w, b), x in net.items() if t - 24 < b <= t and any(
            net.get((w, p), 0.0) * x > 0 for p in range(b - 24, b)))
        volume = trades["token_amount"][(bar <= t) & (bar > t - 24)].sum()
        assert out.iloc[t] == pytest.approx(flow / (volume + 200), abs=1e-9)


def test_neutral_cases():
    f, trades = RepeatTakerFlow(), _trades()
    all_new = trades.assign(taker=np.arange(len(trades)))
    assert (f.compute(_bars(all_new)) == 0.0).all()  # nobody returns
    bars = _bars(trades)
    idle = bars["n_trades"].rolling(24).sum() == 0
    assert idle.sum() >= 5
    assert np.allclose(f.compute(bars)[idle], 0.0, atol=1e-9)


def test_sign_and_yes_no_symmetry():
    f, trades = RepeatTakerFlow(), _trades()
    assert (f.compute(_bars(trades.assign(side="BUY"))).iloc[24:99] > 0.3).all()
    flipped = trades.assign(side=trades["side"].map({"BUY": "SELL", "SELL": "BUY"}))
    assert np.allclose(f.compute(_bars(flipped)), -f.compute(_bars(trades)))


def test_trades_after_the_scheduled_end_are_ignored():
    end = START + pd.Timedelta("80h30min")
    trades = _trades()
    kept = _bars(trades[trades["datetime"] <= end], end)
    pd.testing.assert_frame_equal(_bars(trades, end), kept)


def test_missing_wallets_are_an_error_not_a_zero():
    trades = _trades()
    for column in ("side", "taker"):
        with pytest.raises(ValueError, match="lack the taker wallets"):
            RepeatTakerFlow().compute(_bars(trades.drop(columns=column)))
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


@pytest.fixture
def wallet_env(tmp_path):
    """Two markets that share wallets, read from parquet like the real sample."""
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
def test_env_pairs_feature_with_the_return_after_the_action(wallet_env, market, seed):
    """Also shows that wallets seen in one market do not count as returning in the other."""
    bars = _bars(_trades(seed))
    feature = RepeatTakerFlow().compute(bars).to_numpy()
    wallet_env.reset(options={"market_id": "8" if market == "7" else "7"})
    obs, _ = wallet_env.reset(seed=0, options={"market_id": market})
    last = wallet_env.cfg.lookback - 1  # newest bar visible at reset
    assert np.allclose(obs["window"][:, -1], feature[:32], atol=1e-6)
    for t in range(last, last + 20):
        assert obs["window"][-1, -1] == pytest.approx(feature[t], abs=1e-6)
        obs, reward, _, _, info = wallet_env.step(2)
        nxt = bars.iloc[t + 1]
        assert info["bar_open"] == nxt["open"]
        if t == last:  # the first buy fills at the next open and is marked at its close
            assert nxt["n_trades"] > 0
            paid = (nxt["open"] + 0.005) * (1 + wallet_env.cfg.fee_rate)
            assert reward == pytest.approx(nxt["close"] / paid - 1)


def test_gymnasium_api(wallet_env):
    check_env(wallet_env, skip_render_check=True)
    obs, _ = wallet_env.reset(seed=0)
    assert obs["window"].shape == (32, 8)
    assert obs["window"].dtype == np.float32
    assert wallet_env.observation_space.contains(obs)
    assert wallet_env.observation_space.contains(wallet_env.step(2)[0])
