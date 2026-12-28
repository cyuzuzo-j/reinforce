"""Look-ahead audit of the environment and of every registered feature."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.features import apply_features, available, build
from polymarket_gym.feed import InMemoryFeed
from polymarket_gym.spaces import SCALAR_FEATURES
from tests.conftest import make_constant_bars

TIME = SCALAR_FEATURES.index("time_to_resolution_frac")


def _rollout(bars, end, cfg, yes_payoff=1.0, n_steps=20):
    from polymarket_gym.feed import MarketMeta

    meta = MarketMeta("m", "?", end, yes_payoff, len(bars))
    env = PolymarketDirectionalEnv(config=cfg, feed=InMemoryFeed(bars, meta, cfg))
    obs, info = env.reset(seed=0)
    out = [obs]
    for _ in range(n_steps):
        out.append(env.step(2)[0])
    return out, info


def test_observations_do_not_depend_on_when_trading_stops(tiny_cfg):
    """Same past, same schedule, different early resolution: identical observations."""
    bars = make_constant_bars(200)
    end = bars[0].ts + pd.Timedelta(days=30)
    early, _ = _rollout(bars[:40], end, tiny_cfg)
    late, _ = _rollout(bars, end, tiny_cfg)
    for a, b in zip(early, late, strict=True):
        np.testing.assert_array_equal(a["window"], b["window"])
        np.testing.assert_array_equal(a["scalars"], b["scalars"])


def test_observations_and_reset_info_do_not_reveal_outcome(tiny_cfg):
    bars = make_constant_bars(60)
    yes, info_yes = _rollout(bars, bars[-1].ts, tiny_cfg, yes_payoff=1.0)
    no, info_no = _rollout(bars, bars[-1].ts, tiny_cfg, yes_payoff=0.0)
    assert info_yes == info_no
    for a, b in zip(yes, no, strict=True):
        np.testing.assert_array_equal(a["scalars"], b["scalars"])


def test_time_remaining_follows_the_schedule(tiny_cfg):
    bars = make_constant_bars(100)
    end = bars[0].ts + pd.Timedelta(hours=16)
    obs, _ = _rollout(bars, end, tiny_cfg)  # lookback 8: first obs is 8h into 16h
    values = [o["scalars"][TIME] for o in obs]
    np.testing.assert_allclose(values[:9], np.linspace(0.5, 0.0, 9), atol=1e-6)
    assert values[-1] == 0.0  # stays at zero once the scheduled end has passed


@pytest.fixture(scope="module")
def history() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    n = 260
    close = 1 / (1 + np.exp(-np.cumsum(rng.normal(0, 0.1, n))))
    half = np.abs(rng.normal(0, 0.01, n))
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {
            "open": np.r_[close[0], close[:-1]],
            "high": np.clip(close + half, None, 0.999),
            "low": np.clip(close - half, 0.001, None),
            "close": close,
            "volume_usd": rng.lognormal(3, 1, n),
            "volume_tokens": rng.lognormal(4, 1, n),
            "n_trades": rng.integers(0, 12, n),
            "hl_range": 2 * half,
            "rv": half,
            "event_sum_others": 0.9 - close,
            "event_age": rng.integers(0, 40, n).astype(float),
            "event_move": np.where(np.arange(n) % 3 == 0, 0.0, rng.normal(0, 0.05, n)),
        },
        index=idx,
    )


@pytest.mark.parametrize("name", available())
def test_every_registered_feature_is_causal(name, history):
    """Values up to bar t must not change when later bars are added."""
    full = apply_features(build([name]), history, history)
    for t in (50, 130, 220):
        past = history.iloc[: t + 1]
        got = apply_features(build([name]), past, past)
        new = [c for c in got.columns if not got[c].equals(past.get(c))]
        assert new, f"{name} added no column"
        np.testing.assert_allclose(got[new], full[new].iloc[: t + 1], rtol=1e-4, atol=1e-4)


def test_minimum_episode_length_does_not_select_on_survival():
    from polymarket_gym.config import EnvConfig

    cfg = EnvConfig()
    assert cfg.min_bars_per_episode == cfg.lookback + 1


def test_same_second_trades_keep_their_order(tiny_parquet_paths):
    from polymarket_gym.data import MarketLoader, build_bars

    ts = pd.Timestamp("2024-01-01 00:10", tz="UTC")
    trades = pd.DataFrame({"market_id": "mkt-yes", "datetime": ts,
                           "price": np.linspace(0.2, 0.8, 500),
                           "usd_amount": 1.0, "token_amount": 2.0})
    trades.to_parquet(tiny_parquet_paths["quant"])
    loader = MarketLoader(tiny_parquet_paths["markets"], tiny_parquet_paths["quant"])
    bars = build_bars(loader.load_trades("mkt-yes"), "1h", ts + pd.Timedelta(hours=2))
    loader.close()
    assert bars["open"].iloc[0] == pytest.approx(0.2)
    assert bars["close"].iloc[0] == pytest.approx(0.8)
