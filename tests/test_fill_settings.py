"""Tests for the opt-in fill settings: a spread per fill and no fills in idle bars."""
from __future__ import annotations

import pandas as pd
import pytest

from polymarket_gym.config import EnvConfig
from polymarket_gym.execution import SimulatedVenue
from polymarket_gym.feed import Bar


def _bar(open_: float, n_trades: int = 1) -> Bar:
    ts = pd.Timestamp("2024-01-01", tz="UTC")
    return Bar(ts, open_, open_, open_, open_, 1.0, 1.0, n_trades, 0.0, 0.0)


def test_half_spread_is_paid_on_both_sides():
    cfg = EnvConfig(fee_bps=0.0, half_spread=0.01)
    buy = SimulatedVenue().submit(2, _bar(0.5), 0.0, 1.0, cfg)
    sell = SimulatedVenue().submit(0, _bar(0.5), 2.0, 0.0, cfg)
    assert buy.fill_price == pytest.approx(0.51)
    assert buy.tokens_delta == pytest.approx(1 / 0.51)
    assert sell.fill_price == pytest.approx(0.49)
    assert sell.cash_delta == pytest.approx(0.98)


def test_spread_never_leaves_the_price_range():
    cfg = EnvConfig(fee_bps=0.0, half_spread=0.01)
    assert SimulatedVenue().submit(2, _bar(0.999), 0.0, 1.0, cfg).fill_price == 1.0
    assert SimulatedVenue().submit(0, _bar(0.001), 1.0, 0.0, cfg).cash_delta == 0.0


def test_idle_bars_do_not_fill_when_disabled():
    strict, default = EnvConfig(fill_idle_bars=False), EnvConfig()
    idle = _bar(0.5, n_trades=0)
    for action, tokens, cash in ((2, 0.0, 1.0), (0, 1.0, 0.0)):
        assert SimulatedVenue().submit(action, idle, tokens, cash, strict).tokens_delta == 0.0
        assert SimulatedVenue().submit(action, idle, tokens, cash, default).tokens_delta != 0.0
        assert SimulatedVenue().submit(action, _bar(0.5), tokens, cash, strict).tokens_delta != 0
