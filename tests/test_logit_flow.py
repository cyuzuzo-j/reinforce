"""Look-ahead and integration tests for ``features/logit_flow.py``."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from polymarket_gym.features import registry
from polymarket_gym.features.logit_flow import LogitTrendZ, VolumeSurpriseZ

# ``@register`` returns the registered *instance*, so these are already objects.
FEATURES = [LogitTrendZ, VolumeSurpriseZ]
IDS = [f.name for f in FEATURES]


def _bars(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    logit = np.cumsum(rng.normal(0.0, 0.15, n))
    close = 1.0 / (1.0 + np.exp(-logit))
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    vol = rng.lognormal(5.0, 1.0, n) * (rng.random(n) > 0.2)
    return pd.DataFrame(
        {"close": close, "volume_usd": vol, "high": close, "low": close}, index=idx
    )


@dataclass
class _LeakyTrend:
    """Deliberately peeks one bar ahead; used to prove the tests have power."""

    name: str = "leaky"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        return history_df["close"].shift(-1).ffill().fillna(0.0)


def _is_prefix_invariant(feature, df: pd.DataFrame, cut: int) -> bool:
    full = feature.compute(df).iloc[:cut].to_numpy()
    prefix = feature.compute(df.iloc[:cut]).to_numpy()
    return bool(np.array_equal(full, prefix))


@pytest.mark.parametrize("feature", FEATURES, ids=IDS)
@pytest.mark.parametrize("cut", [5, 40, 150, 299])
def test_prefix_invariance(feature, cut):
    assert _is_prefix_invariant(feature, _bars(), cut)


@pytest.mark.parametrize("feature", FEATURES, ids=IDS)
def test_future_perturbation_does_not_change_past(feature):
    df = _bars()
    cut = 120
    noisy = df.copy()
    rng = np.random.default_rng(99)
    noisy.iloc[cut:, noisy.columns.get_loc("close")] = rng.uniform(0.01, 0.99, len(df) - cut)
    noisy.iloc[cut:, noisy.columns.get_loc("volume_usd")] = rng.uniform(0, 1e6, len(df) - cut)
    a = feature.compute(df).iloc[:cut].to_numpy()
    b = feature.compute(noisy).iloc[:cut].to_numpy()
    np.testing.assert_array_equal(a, b)


def test_leak_detector_has_power():
    assert not _is_prefix_invariant(_LeakyTrend(), _bars(), 150)


@pytest.mark.parametrize("feature", FEATURES, ids=IDS)
def test_shifted_target_has_no_correlation(feature):
    """Future returns are independent noise: a causal feature cannot predict them.

    The leaky variant, by construction, is strongly correlated with the
    forward-shifted target, which calibrates the threshold.
    """
    df = _bars(n=4000, seed=3)
    target = np.log(df["close"]).diff().shift(-1)  # r_{t+1}: forward-shifted
    ok = target.notna()
    corr = np.corrcoef(feature.compute(df)[ok], target[ok])[0, 1]
    leak = np.corrcoef(_LeakyTrend().compute(df)[ok], target[ok])[0, 1]
    assert abs(corr) < 0.05
    assert abs(leak) > abs(corr)


@pytest.mark.parametrize("feature", FEATURES, ids=IDS)
def test_bounded_finite_and_window_aligned(feature):
    df = _bars()
    window = df.tail(32).copy()
    out = feature.apply(window.copy(), df)
    col = out[feature.name]
    assert len(col) == 32 and out.index.equals(window.index)
    assert np.isfinite(col).all() and (col.abs() <= 5.0).all()


def test_constant_price_and_zero_volume_are_neutral():
    df = _bars()
    df["close"] = 0.5
    df["volume_usd"] = 0.0
    for feature in FEATURES:
        assert (feature.compute(df) == 0.0).all()


def test_registered_via_registry():
    names = registry.available()
    assert "logit_trend_z" in names and "volume_surprise_z" in names


def test_env_obs_space_includes_new_features():
    from polymarket_gym.config import EnvConfig
    from polymarket_gym.feed import Bar
    from polymarket_gym.spaces import (
        N_WINDOW_FEATURES,
        _extra_features_block,
        _history_to_df,
        build_observation_space,
    )

    cfg = EnvConfig(lookback=16, extra_features=("logit_trend_z", "volume_surprise_z"))
    space = build_observation_space(cfg)
    assert space["window"].shape == (16, N_WINDOW_FEATURES + 2)
    df = _bars(n=40)
    hist = [
        Bar(ts, r.close, r.high, r.low, r.close, r.volume_usd, 1.0, 1, 0.0, 0.0)
        for ts, r in df.iterrows()
    ]
    assert _history_to_df(hist).shape[0] == 40
    block = _extra_features_block(hist, cfg)
    assert block.shape == (16, 2) and np.isfinite(block).all()
