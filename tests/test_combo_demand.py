"""Tests for ``combo_demand`` and the bar columns it reads."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from polymarket_gym.combo_flow import COMBO_COLUMNS, combo_columns
from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.features import available, get
from polymarket_gym.features.combo_demand import ComboDemand
from polymarket_gym.feed import HistoricalFeed

NAME = "combo_demand"
START = pd.Timestamp("2026-01-01", tz="UTC")
END = START + pd.Timedelta("9D")
HOUR = pd.Timedelta("1h")
CUTS = [0, 1, 23, 24, 47, 60, 105, 150, 190]


def _trades(seed: int = 0, n: int = 1500) -> pd.DataFrame:
    """200 hours of trades with a long idle gap."""
    rng = np.random.default_rng(seed)
    seconds = np.sort(rng.integers(0, 200 * 3600, n))
    trades = pd.DataFrame({
        "datetime": START + pd.to_timedelta(seconds, "s"),
        "price": np.clip(0.5 + np.cumsum(rng.normal(0, 0.005, n)), 0.02, 0.98),
        "usd_amount": rng.uniform(1, 50, n), "token_amount": rng.lognormal(3, 1.5, n)})
    hour = seconds // 3600
    return trades[(hour < 100) | (hour >= 130)].reset_index(drop=True)


def _legs(seed: int = 0, n: int = 900, yes: float = 0.65) -> pd.DataFrame:
    """Combos over 220 hours, so some fall after the last bar."""
    rng = np.random.default_rng(seed + 100)
    seconds = np.sort(rng.integers(0, 220 * 3600, n))
    return pd.DataFrame({"datetime": START + pd.to_timedelta(seconds, "s"),
                         "needs_yes": rng.random(n) < yes})


def _bars(seed: int = 0, legs: pd.DataFrame | None = None) -> pd.DataFrame:
    bars = build_bars(_trades(seed), "1h", END)
    return bars.join(combo_columns(_legs(seed) if legs is None else legs, bars.index, "1h"))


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


# --- bar columns --------------------------------------------------------------

def test_counts_match_a_bar_by_bar_calculation():
    bars, legs = _bars(), _legs()
    for ts, row in bars.iloc[::7].iterrows():
        own = legs[(legs["datetime"] >= ts) & (legs["datetime"] < ts + HOUR)]
        assert row["combo_yes"] == own["needs_yes"].sum()
        assert row["combo_no"] == (~own["needs_yes"]).sum()
    inside = legs["datetime"] < bars.index[-1] + HOUR
    assert bars[COMBO_COLUMNS].to_numpy().sum() == inside.sum() < len(legs)


def test_later_combos_never_change_earlier_values():
    """Perturbs the raw Combos, the input of the bar columns."""
    legs, f = _legs(), ComboDemand()
    full = f.compute(_bars(legs=legs))
    for t in CUTS:
        past = legs["datetime"] < full.index[t] + HOUR
        flipped = legs.assign(needs_yes=legs["needs_yes"] ^ ~past)
        for other in (legs[past], flipped):
            got = f.compute(_bars(legs=other))
            assert np.array_equal(got.iloc[: t + 1], full.iloc[: t + 1])
        if t < 150:
            assert not got.equals(full)  # the perturbation did something


# --- the feature ----------------------------------------------------------------

def test_perturbing_future_bars_changes_nothing():
    df, f = _bars(), ComboDemand()
    assert len(df) == 200
    assert f.compute(df).std() > 0.02  # the check is not vacuous
    assert not _leaks(f.compute, df)


def test_bar_check_catches_planted_leaks():
    df, f = _bars(), ComboDemand()
    assert _leaks(_future_return, df)
    assert _leaks(lambda d: f.compute(d) + 0.01 * _future_return(d), df)
    assert _leaks(lambda d: f.compute(d.shift(-1).ffill()), df)
    assert _leaks(lambda d: f.compute(d) / f.compute(d).std(), df)


def test_hand_worked_example_and_window_edge():
    index = pd.date_range(START, periods=30, freq="1h")
    df = pd.DataFrame(0.0, index=index, columns=COMBO_COLUMNS)
    df.iloc[2] = [6.0, 2.0]
    df.iloc[4] = [0.0, 12.0]
    out = ComboDemand().compute(df)
    assert (out.iloc[:2] == 0).all()
    assert np.allclose(out.iloc[2:4], 4 / 18)
    assert np.allclose(out.iloc[4:26], -8 / 30)  # bar 25 is the last that still sees bar 2
    assert np.allclose(out.iloc[26:28], -12 / 22)
    assert (out.iloc[28:] == 0).all()


def test_yes_no_symmetry():
    df, f = _bars(), ComboDemand()
    swapped = df.rename(columns={"combo_yes": "combo_no", "combo_no": "combo_yes"})
    assert np.allclose(f.compute(swapped), -f.compute(df))


def test_missing_combo_data_is_an_error_not_a_zero():
    with pytest.raises(ValueError, match="lack Combo counts"):
        ComboDemand().compute(_bars().assign(combo_no=np.nan))


def test_apply_equals_full_history_and_keeps_input():
    df, f = _bars(), get(NAME)
    assert NAME in available()
    before = df.copy()
    for end in (32, 55, 120, 200):
        hist = df.iloc[:end]
        for given in (hist, hist.tail(32 + f.history_bars)):
            got = f.apply(given.tail(32), given)[NAME]
            assert got.dtype == np.float32
            assert np.allclose(got, f.compute(hist).tail(32), atol=1e-6)
    pd.testing.assert_frame_equal(df, before)


# --- the environment ----------------------------------------------------------

def _write(root, with_legs: bool = True) -> PolymarketDirectionalEnv:
    """Market 7 and 8 have opposite demand, 9 has no Combos. Read like the real sample."""
    pd.concat([_trades(s).assign(market_id=m) for s, m in enumerate("789")]).to_parquet(
        root / "quant.parquet", index=False)
    pd.DataFrame({"market_id": list("789"), "question": "?", "end_date": END, "closed": True,
                  "outcome_prices": ["[1, 0]", "[0, 1]", "[0, 1]"]}).to_parquet(
                      root / "markets.parquet")
    if with_legs:
        pd.concat([_legs(0).assign(market_id="7"), _legs(1, yes=0.2).assign(market_id="8")]
                  ).to_parquet(root / "combo_legs.parquet", index=False)
    cfg = EnvConfig(initial_cash=1.0, extra_features=(NAME,), half_spread=0.005,
                    fill_idle_bars=False)
    return PolymarketDirectionalEnv(
        cfg, HistoricalFeed(MarketLoader(root / "markets.parquet", root / "quant.parquet"), cfg))


@pytest.fixture
def combo_env(tmp_path):
    env = _write(tmp_path)
    yield env
    env.close()


@pytest.mark.parametrize(("market", "seed", "yes"), [("7", 0, 0.65), ("8", 1, 0.2)])
def test_env_pairs_feature_with_the_return_after_the_action(combo_env, market, seed, yes):
    """Also shows that no state crosses from the market played before."""
    bars = _bars(seed, _legs(seed, yes=yes))
    feature = ComboDemand().compute(bars).to_numpy()
    combo_env.reset(options={"market_id": "8" if market == "7" else "7"})
    obs, _ = combo_env.reset(seed=0, options={"market_id": market})
    last = combo_env.cfg.lookback - 1  # newest bar visible at reset
    assert np.allclose(obs["window"][:, -1], feature[:32], atol=1e-6)
    for t in range(last, last + 40):
        assert np.allclose(obs["window"][:, -1], feature[t - 31 : t + 1], atol=1e-6)
        obs, reward, _, _, info = combo_env.step(2)
        nxt = bars.iloc[t + 1]
        assert info["bar_open"] == nxt["open"]
        if t == last:  # the first buy fills at the next open and is marked at its close
            assert nxt["n_trades"] > 0
            paid = (nxt["open"] + 0.005) * (1 + combo_env.cfg.fee_rate)
            assert reward == pytest.approx(nxt["close"] / paid - 1)


def test_market_without_combos_reads_zero_and_missing_file_raises(combo_env, tmp_path):
    obs, _ = combo_env.reset(seed=0, options={"market_id": "9"})
    assert (obs["window"][:, -1] == 0).all()
    other = tmp_path / "bare"
    other.mkdir()
    bare = _write(other, with_legs=False)
    with pytest.raises(ValueError, match="lack Combo counts"):
        bare.reset(seed=0, options={"market_id": "7"})
    bare.close()


def test_gymnasium_api(combo_env):
    check_env(combo_env, skip_render_check=True)
    obs, _ = combo_env.reset(seed=0)
    assert obs["window"].shape == (32, 8)
    assert obs["window"].dtype == np.float32
    assert combo_env.observation_space.contains(obs)
    assert combo_env.observation_space.contains(combo_env.step(2)[0])
