"""Look-ahead / leakage tests for the order-flow and logit-momentum features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from polymarket_gym.features import apply_features, build

NEW_FEATURES = ["chaikin_money_flow", "logit_momentum_z"]


@pytest.fixture
def history() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 200
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    close = np.clip(0.5 + np.cumsum(rng.normal(0, 0.02, n)), 0.02, 0.98)
    spread = rng.uniform(0.0, 0.02, n)
    return pd.DataFrame(
        {
            "open": close,
            "high": np.minimum(close + spread, 0.999),
            "low": np.maximum(close - rng.uniform(0.0, 0.02, n), 0.001),
            "close": close,
            "volume_usd": rng.uniform(0, 1000, n) * (rng.random(n) > 0.2),
            "volume_tokens": rng.uniform(0, 5000, n),
            "n_trades": rng.integers(0, 50, n),
            "hl_range": spread,
            "rv": rng.uniform(0, 0.05, n),
        },
        index=idx,
    )


def _features_on(history: pd.DataFrame, end: int) -> pd.DataFrame:
    hist = history.iloc[:end]
    return apply_features(build(NEW_FEATURES), hist.copy(), hist)[NEW_FEATURES]


@pytest.mark.parametrize("t", [5, 30, 120, 199])
def test_prefix_invariance(history, t):
    """Value at t computed on history[:t+1] equals value at t on the full history."""
    full = _features_on(history, len(history))
    prefix = _features_on(history, t + 1)
    np.testing.assert_allclose(
        prefix.iloc[-1].to_numpy(), full.iloc[t].to_numpy(), atol=1e-6
    )


def test_future_shift_does_not_leak(history):
    """Shift the target series forward: corrupting all bars after t must not move f_{<=t}."""
    t = 100
    corrupted = history.copy()
    future = corrupted.index[t + 1 :]
    shifted = history["close"].shift(-1).ffill()  # next-bar target, i.e. the future
    corrupted.loc[future, "close"] = 1.0 - shifted.loc[future]
    corrupted.loc[future, "volume_usd"] *= 1_000.0
    base = _features_on(history, len(history)).iloc[: t + 1]
    pert = _features_on(corrupted, len(corrupted)).iloc[: t + 1]
    pd.testing.assert_frame_equal(base, pert)


def test_feature_cannot_predict_shuffled_future_by_construction(history):
    """Feature at t is uncorrelated with a *permuted* future return (sanity, not alpha)."""
    feats = _features_on(history, len(history))
    fwd = np.log(history["close"]).diff().shift(-1)
    rng = np.random.default_rng(0)
    perm = pd.Series(rng.permutation(fwd.fillna(0).to_numpy()), index=fwd.index)
    for col in NEW_FEATURES:
        assert abs(np.corrcoef(feats[col], perm)[0, 1]) < 0.3


def test_bounds_and_no_nans(history):
    feats = _features_on(history, len(history))
    assert not feats.isnull().any().any()
    assert feats["chaikin_money_flow"].abs().max() <= 1.0 + 1e-6
    assert feats["logit_momentum_z"].abs().max() <= 5.0


def test_flat_market_is_neutral(history):
    flat = history.copy()
    flat[["open", "high", "low", "close"]] = 0.5
    flat["volume_usd"] = 0.0
    feats = _features_on(flat, len(flat))
    assert (feats == 0.0).all().all()


def test_env_check_with_new_features(in_memory_feed_factory):
    from gymnasium.utils.env_checker import check_env

    from polymarket_gym.config import EnvConfig
    from polymarket_gym.env import PolymarketDirectionalEnv
    from polymarket_gym.spaces import N_WINDOW_FEATURES
    from tests.conftest import make_two_phase_bars

    cfg = EnvConfig(
        lookback=8, min_bars_per_episode=24, extra_features=tuple(NEW_FEATURES)
    )
    bars = make_two_phase_bars(120, open_price=0.4, close_price=0.6)
    env = PolymarketDirectionalEnv(
        config=cfg, feed=in_memory_feed_factory(bars, cfg=cfg)
    )
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs["window"].shape == (8, N_WINDOW_FEATURES + 2)
    obs, *_ = env.step(2)
    assert np.isfinite(obs["window"]).all()
