"""Tests for partial positions and the log reward. Both are off by default."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from polymarket_gym.config import EnvConfig
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.execution import SimulatedVenue
from polymarket_gym.feed import Bar, InMemoryFeed, MarketMeta

SIZES = (0.25, 0.5, 1.0)


def _bar(price: float, hour: int = 0) -> Bar:
    ts = pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(hours=hour)
    return Bar(ts, price, price, price, price, 1.0, 1.0, 1, 0.0, 0.0)


def _env(prices: list[float], payoff: float = 0.0, **kw) -> PolymarketDirectionalEnv:
    cfg = EnvConfig(lookback=4, min_bars_per_episode=5, initial_cash=1.0,
                    **{"bet_sizes": SIZES, "fee_bps": 0.0, **kw})
    bars = [_bar(p, i) for i, p in enumerate(prices)]
    meta = MarketMeta("m", "?", bars[-1].ts + pd.Timedelta("1h"), payoff, len(bars))
    return PolymarketDirectionalEnv(cfg, InMemoryFeed(bars, meta, cfg))


def test_default_is_still_the_all_in_agent():
    env = _env([0.5] * 8, bet_sizes=(1.0,))
    assert env.action_space.n == 3
    env.reset()
    obs, *_, info = env.step(2)
    assert info["cash"] == 0.0 and info["position_tokens"] == pytest.approx(2.0)
    assert obs["scalars"][0] == 1.0


def test_each_action_reaches_its_share_and_the_agent_sees_it():
    env = _env([0.5] * 12)
    assert env.action_space.n == 5
    env.reset()
    for action, share in ((2, 0.25), (3, 0.5), (4, 1.0), (1, 1.0), (2, 0.25), (0, 0.0)):
        obs, *_, info = env.step(action)
        assert info["position_tokens"] * 0.5 == pytest.approx(share)
        assert info["cash"] == pytest.approx(1 - share)
        assert obs["scalars"][0] == pytest.approx(share)
    with pytest.raises(ValueError, match="action must be"):
        env.step(5)


def test_partial_buy_and_sell_pay_spread_and_fee():
    cfg = EnvConfig(bet_sizes=SIZES, half_spread=0.01, fee_bps=100.0)
    buy = SimulatedVenue().submit(3, _bar(0.5), 0.0, 1.0, cfg)
    assert buy.cash_delta == -0.5
    assert buy.tokens_delta == pytest.approx(0.5 / (0.51 * 1.01))
    sell = SimulatedVenue().submit(3, _bar(0.5), 2.0, 0.0, cfg)
    assert sell.tokens_delta == pytest.approx(-1.0)
    assert sell.cash_delta == pytest.approx(0.49 * 0.99)


def test_small_drifts_do_not_trade():
    cfg, venue = EnvConfig(bet_sizes=SIZES), SimulatedVenue()
    assert venue.submit(3, _bar(0.55), 1.0, 0.5, cfg).tokens_delta == 0.0  # holds 52 %
    assert venue.submit(3, _bar(0.90), 1.0, 0.5, cfg).tokens_delta < 0.0  # holds 64 %


@pytest.mark.parametrize("payoff", [0.0, 1.0])
def test_rewards_add_up_to_the_final_account(payoff):
    for kind in ("linear", "log"):
        env = _env([0.5, 0.5, 0.5, 0.5, 0.5, 0.6, 0.4, 0.5], payoff, reward=kind)
        env.reset()
        total, done = 0.0, False
        while not done:
            _, reward, done, _, info = env.step(3)
            total += reward
        want = np.log(info["pv"]) if kind == "log" else info["pv"] - 1.0
        assert total == pytest.approx(want)


def test_losing_everything_gives_a_finite_log_reward():
    env = _env([0.5] * 5, payoff=0.0, reward="log")
    env.reset()
    env.step(4)
    _, reward, done, _, info = env.step(1)
    assert done and info["pv"] == 0.0
    assert reward == pytest.approx(np.log(0.01))


def _best_size(reward: str, chance: float) -> float:
    """Size with the highest expected reward for a 50-cent token that wins with ``chance``."""
    score = []
    for action in (1, 2, 3, 4):
        totals = []
        for payoff in (1.0, 0.0):
            env = _env([0.5] * 5, payoff, reward=reward)
            env.reset()
            totals.append(env.step(action)[1] + env.step(1)[1])
        score.append(chance * totals[0] + (1 - chance) * totals[1])
    return (0.0, *SIZES)[int(np.argmax(score))]


def test_only_the_log_reward_makes_small_bets_best():
    assert [_best_size("linear", p) for p in (0.45, 0.6, 0.75)] == [0.0, 1.0, 1.0]
    assert [_best_size("log", p) for p in (0.45, 0.6, 0.75)] == [0.0, 0.25, 0.5]


@pytest.mark.parametrize("bad", [{"bet_sizes": ()}, {"bet_sizes": (0.5, 0.25)},
                                 {"bet_sizes": (0.5, 1.5)}, {"bet_sizes": (0.05, 1.0)},
                                 {"reward": "other"}])
def test_bad_settings_are_refused(bad):
    with pytest.raises(ValueError):
        EnvConfig(**bad)


def test_gymnasium_api():
    check_env(_env([0.5] * 40), skip_render_check=True)
