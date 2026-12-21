from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from polymarket_gym.features.logit_momentum_20261216 import (
    LogitMomentumZ,
    logit_returns,
)


def _logit_walk(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    log_odds = np.cumsum(rng.normal(0.0, 0.1, n))
    close = 1.0 / (1.0 + np.exp(-log_odds))
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"close": close}, index=idx)


@pytest.fixture
def feat() -> LogitMomentumZ:
    # ``@register`` returns the registered instance; copy it for test isolation.
    return replace(LogitMomentumZ)


def test_registered():
    from polymarket_gym import features

    assert "logit_momentum_z_20261216" in features.available()


def test_output_shape_and_no_nans(feat):
    hist = _logit_walk(200, seed=1)
    window = hist.tail(32).copy()
    out = feat.apply(window.copy(), hist)
    assert out.shape == (32, 2)
    assert not out[feat.name].isnull().any()
    assert out[feat.name].abs().max() <= feat.clip


def test_warmup_is_zero_filled(feat):
    hist = _logit_walk(feat.min_periods + 5, seed=2)
    z = feat.compute(hist)
    assert not z.isnull().any()
    assert (z.iloc[: feat.min_periods - 1] == 0.0).all()


def test_prefix_invariance(feat):
    """Value at t computed on history[:t+1] equals value at t on full history."""
    hist = _logit_walk(150, seed=3)
    full = feat.compute(hist)
    for t in range(0, len(hist), 7):
        prefix = feat.compute(hist.iloc[: t + 1])
        assert prefix.iloc[-1] == pytest.approx(full.iloc[t], abs=1e-9)


def test_future_shock_does_not_leak(feat):
    hist = _logit_walk(150, seed=4)
    t = 90
    shocked = hist.copy()
    rng = np.random.default_rng(99)
    shocked.iloc[t + 1 :, 0] = rng.uniform(0.01, 0.99, len(hist) - t - 1)
    a = feat.compute(hist).iloc[: t + 1]
    b = feat.compute(shocked).iloc[: t + 1]
    pd.testing.assert_series_equal(a, b)


def test_forward_shifted_target_uncorrelated(feat):
    """Feature correlates with past momentum, not with the shifted (future) return."""
    hist = _logit_walk(5000, seed=5)
    z = feat.compute(hist)
    r = logit_returns(hist["close"], feat.eps)
    fwd = r.shift(-1)
    past_mom = r.rolling(feat.horizon).sum()
    mask = fwd.notna() & past_mom.notna() & (np.arange(len(z)) >= feat.vol_window)
    rho_fwd = np.corrcoef(z[mask], fwd[mask])[0, 1]
    rho_past = np.corrcoef(z[mask], past_mom[mask])[0, 1]
    assert abs(rho_fwd) < 0.1
    assert rho_past > 0.9


def test_price_level_invariance(feat):
    """Same log-odds path shifted toward the bound yields identical z."""
    hist = _logit_walk(120, seed=6)
    lo = np.log(hist["close"]) - np.log1p(-hist["close"])
    shifted = hist.copy()
    shifted["close"] = 1.0 / (1.0 + np.exp(-(lo + 2.5)))
    np.testing.assert_allclose(
        feat.compute(hist).to_numpy(), feat.compute(shifted).to_numpy(), atol=1e-6
    )


def test_env_observation_includes_feature(in_memory_feed_factory):
    from gymnasium.utils.env_checker import check_env

    from polymarket_gym.config import EnvConfig
    from polymarket_gym.env import PolymarketDirectionalEnv
    from polymarket_gym.spaces import N_WINDOW_FEATURES
    from tests.conftest import make_two_phase_bars

    cfg = EnvConfig(
        bar_size="1h", lookback=8, min_bars_per_episode=24,
        extra_features=("logit_momentum_z_20261216",),
    )
    bars = make_two_phase_bars(120, open_price=0.4, close_price=0.6)
    env = PolymarketDirectionalEnv(config=cfg, feed=in_memory_feed_factory(bars, cfg=cfg))
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs["window"].shape == (8, N_WINDOW_FEATURES + 1)
    obs, *_ = env.step(1)
    assert np.isfinite(obs["window"]).all()
