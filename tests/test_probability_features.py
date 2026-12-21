"""Look-ahead / leakage and invariant tests for probability-space features."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from polymarket_gym.features.probability_space import LogitMomentumZ, SignedFlowZ

FEATURES = [LogitMomentumZ(), SignedFlowZ()]
IDS = [f.name for f in FEATURES]


def _random_history(n: int = 200, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    logit = np.cumsum(rng.normal(0.0, 0.15, n))
    close = 1.0 / (1.0 + np.exp(-logit))
    close[50:55] = close[49]  # flat stretch exercises zero-variance paths
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume_usd": rng.lognormal(5.0, 1.0, n),
        },
        index=idx,
    )


class _LeakyFeature:
    """Deliberately uses the next bar's close — the leakage test must catch it."""

    name = "leaky"

    def compute(self, history_df: pd.DataFrame) -> pd.Series:
        return history_df["close"].shift(-1).fillna(0.0)


def _prefix_invariant(feature, hist: pd.DataFrame, cuts: range) -> bool:
    full = feature.compute(hist).to_numpy()
    for t in cuts:
        partial = feature.compute(hist.iloc[: t + 1]).to_numpy()
        if not np.allclose(partial, full[: t + 1], atol=1e-9, rtol=0.0):
            return False
    return True


@pytest.mark.parametrize("feature", FEATURES, ids=IDS)
def test_prefix_invariance_no_lookahead(feature):
    hist = _random_history()
    assert _prefix_invariant(feature, hist, range(0, len(hist), 7))


def test_leakage_test_has_power():
    """The prefix test must FAIL for a feature that peeks one bar ahead."""
    hist = _random_history()
    assert not _prefix_invariant(_LeakyFeature(), hist, range(10, 60, 5))


@pytest.mark.parametrize("feature", FEATURES, ids=IDS)
def test_future_perturbation_does_not_change_past(feature):
    hist = _random_history()
    t = 120
    tampered = hist.copy()
    rng = np.random.default_rng(99)
    tail = tampered.iloc[t + 1 :]
    tampered.iloc[t + 1 :, tampered.columns.get_loc("close")] = rng.permutation(
        tail["close"].to_numpy()
    )
    tampered.iloc[t + 1 :, tampered.columns.get_loc("volume_usd")] *= 3.0
    a = feature.compute(hist).to_numpy()[: t + 1]
    b = feature.compute(tampered).to_numpy()[: t + 1]
    np.testing.assert_allclose(a, b, atol=1e-12)


@pytest.mark.parametrize("feature", FEATURES, ids=IDS)
def test_shifted_target_not_trivially_predicted(feature):
    """Feature at t vs forward target y_t = close_{t+1} - close_t.

    A leaky feature built from the shifted target correlates ~1; the real
    feature must not (it only sees information up to t).
    """
    hist = _random_history(n=600, seed=3)
    target = hist["close"].shift(-1) - hist["close"]
    feat = feature.compute(hist)
    mask = target.notna()
    corr = np.corrcoef(feat[mask], target[mask])[0, 1]
    leak_corr = np.corrcoef(target[mask], target[mask])[0, 1]
    assert leak_corr > 0.999
    assert abs(corr) < 0.5


@pytest.mark.parametrize("feature", FEATURES, ids=IDS)
def test_invariants(feature):
    hist = _random_history()
    window = hist.tail(32).copy()
    out = feature.apply(window.copy(), hist)
    col = out[feature.name]
    assert len(col) == 32
    assert col.dtype == np.float32
    assert np.isfinite(col.to_numpy()).all()
    assert col.abs().max() <= 5.0
    pd.testing.assert_index_equal(out.index, window.index)


@pytest.mark.parametrize("feature", FEATURES, ids=IDS)
def test_constant_prices_are_neutral(feature):
    hist = _random_history()
    hist["close"] = 0.5
    out = feature.compute(hist)
    assert (out == 0.0).all()


def test_logit_scaling_amplifies_tail_moves():
    """A 1c move at p=0.97 must score higher than the same move at p=0.50."""
    f = LogitMomentumZ(k=1, vol_window=4, min_periods=2)
    idx = pd.date_range("2024-01-01", periods=6, freq="1h", tz="UTC")
    mid = pd.DataFrame({"close": [0.50, 0.505, 0.50, 0.505, 0.50, 0.51]}, index=idx)
    tail = pd.DataFrame({"close": [0.96, 0.965, 0.96, 0.965, 0.96, 0.97]}, index=idx)
    assert f.compute(tail).iloc[-1] > f.compute(mid).iloc[-1] > 0.0


def test_env_integration_reset_and_step(in_memory_feed_factory):
    from gymnasium.utils.env_checker import check_env

    from polymarket_gym.config import EnvConfig
    from polymarket_gym.env import PolymarketDirectionalEnv
    from polymarket_gym.spaces import N_WINDOW_FEATURES
    from tests.conftest import make_two_phase_bars

    cfg = EnvConfig(
        bar_size="1h",
        lookback=8,
        min_bars_per_episode=24,
        extra_features=("logit_momentum_z_20261128", "signed_flow_z"),
    )
    bars = make_two_phase_bars(120, open_price=0.4, close_price=0.6)
    env = PolymarketDirectionalEnv(config=cfg, feed=in_memory_feed_factory(bars, cfg=cfg))
    expected = (8, N_WINDOW_FEATURES + 2)
    assert env.observation_space["window"].shape == expected
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs["window"].shape == expected
    obs, *_ = env.step(2)
    assert obs["window"].shape == expected
    assert np.isfinite(obs["window"]).all()
