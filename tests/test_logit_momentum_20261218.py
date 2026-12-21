from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from polymarket_gym.config import EnvConfig
from polymarket_gym.features import apply_features, build
from polymarket_gym.features.logit_momentum_20261218 import COLUMN, logit_momentum_z
from polymarket_gym.spaces import build_observation_space, n_window_features

PARAMS = {"lookback": 8, "vol_window": 48, "min_periods": 8, "eps": 0.01, "clip": 5.0}


@pytest.fixture
def history() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 200
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    logit = np.cumsum(rng.normal(0.0, 0.15, n))
    close = 1.0 / (1.0 + np.exp(-logit))
    return pd.DataFrame({"close": close, "high": close, "low": close}, index=idx)


def test_registered_and_applied(history):
    window = history.tail(32)
    out = apply_features(build([COLUMN]), window, history)
    assert COLUMN in out.columns
    assert out[COLUMN].notna().all()
    assert out[COLUMN].abs().max() <= 5.0


def test_prefix_invariance_no_lookahead(history):
    """Feature at t computed on history[:t+1] must equal full-history value at t."""
    full = logit_momentum_z(history["close"], **PARAMS)
    for t in range(1, len(history), 7):
        part = logit_momentum_z(history["close"].iloc[: t + 1], **PARAMS)
        assert part.iloc[-1] == pytest.approx(full.iloc[t], abs=1e-12)


@pytest.mark.parametrize("shift", [1, 5, 24])
def test_future_shifted_target_does_not_leak(history, shift):
    """Overwrite the future with the forward-shifted target; the past must not move."""
    t = 120
    base = logit_momentum_z(history["close"], **PARAMS)
    forward_target = history["close"].shift(-shift).ffill()
    tampered = history["close"].copy()
    start = t + 1
    tampered.iloc[start:] = forward_target.iloc[start:].to_numpy()[::-1]
    after = logit_momentum_z(tampered, **PARAMS)
    np.testing.assert_array_equal(base.iloc[: t + 1].to_numpy(), after.iloc[: t + 1].to_numpy())


def test_constant_price_is_neutral():
    idx = pd.date_range("2024-01-01", periods=60, freq="1h", tz="UTC")
    z = logit_momentum_z(pd.Series(0.4, index=idx), **PARAMS)
    assert (z == 0.0).all()


def test_extreme_prices_finite():
    idx = pd.date_range("2024-01-01", periods=60, freq="1h", tz="UTC")
    s = pd.Series(np.r_[np.zeros(30), np.ones(30)], index=idx)
    z = logit_momentum_z(s, **PARAMS)
    assert np.isfinite(z).all()


def test_observation_space_grows():
    cfg = EnvConfig(extra_features=(COLUMN,))
    space = build_observation_space(cfg)
    assert space["window"].shape == (cfg.lookback, n_window_features(EnvConfig()) + 1)
