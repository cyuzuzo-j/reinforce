"""Temporal-leakage proofs and invariants for the ``logit_flow_z_20261125`` feature."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from polymarket_gym.features.logit_flow_20261125 import (
    LogitFlowZ,
    causal_expanding_zscore,
    logit,
    volume_weighted_logit_momentum,
)

N_BARS = 600
# NB: ``@register`` returns the registered *instance*, so LogitFlowZ is an object.


def _random_walk_df(n: int = N_BARS, seed: int = 7) -> pd.DataFrame:
    """i.i.d. logit random walk: future returns are unpredictable by construction."""
    rng = np.random.default_rng(seed)
    ell = np.cumsum(rng.normal(0.0, 0.08, n))
    close = 1.0 / (1.0 + np.exp(-ell))
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {"close": close, "volume_usd": rng.lognormal(5.0, 1.0, n)}, index=idx
    )


def _full_series(df: pd.DataFrame, feat) -> np.ndarray:
    return feat.apply(df.copy(), df)[feat.name].to_numpy()


def test_prefix_invariance_proves_no_lookahead():
    df = _random_walk_df(200)
    feat = LogitFlowZ
    full = _full_series(df, feat)
    prefix = np.array(
        [_full_series(df.iloc[: t + 1], feat)[-1] for t in range(len(df))]
    )
    np.testing.assert_array_equal(prefix, full)


@pytest.mark.parametrize("cut", [30, 100, 250])
def test_future_perturbation_leaves_past_untouched(cut):
    df = _random_walk_df(300)
    feat = LogitFlowZ
    base = _full_series(df, feat)
    rng = np.random.default_rng(cut)
    tampered = df.copy()
    tampered.iloc[cut:, 0] = rng.uniform(0.01, 0.99, len(df) - cut)
    tampered.iloc[cut:, 1] = rng.lognormal(9.0, 2.0, len(df) - cut)
    after = _full_series(tampered, feat)
    np.testing.assert_array_equal(after[:cut], base[:cut])
    assert not np.allclose(after[cut:], base[cut:])


def test_forward_shifted_target_is_uncorrelated():
    df = _random_walk_df()
    z = pd.Series(_full_series(df, LogitFlowZ), index=df.index)
    ret = logit(df["close"]).diff()
    target_next = ret.shift(-1)  # strictly-future target
    mask = target_next.notna() & ret.notna()
    n = int(mask.sum())
    leak_corr = np.corrcoef(z[mask], target_next[mask])[0, 1]
    power_corr = np.corrcoef(z[mask], ret[mask])[0, 1]
    assert abs(leak_corr) < 4.0 / np.sqrt(n), f"future leakage corr={leak_corr:.3f}"
    assert power_corr > 0.2, f"test lacks power, contemporaneous corr={power_corr:.3f}"


def test_zscore_excludes_current_observation():
    x = pd.Series([0.0, 1.0, 0.0, 1.0, 100.0])
    z = causal_expanding_zscore(x, min_periods=4, clip=1e9)
    mu, sd = x.iloc[:4].mean(), x.iloc[:4].std()
    assert z.iloc[-1] == pytest.approx((100.0 - mu) / sd)
    assert z.iloc[:4].isna().all()


def test_momentum_handles_zero_volume_and_extremes():
    close = pd.Series([0.0, 1.0, 0.5, 0.5])
    vol = pd.Series([0.0, 0.0, 0.0, 0.0])
    m = volume_weighted_logit_momentum(close, vol, window=3)
    assert np.isfinite(m).all()
    assert (m == 0.0).all()


def test_window_output_is_bounded_and_finite():
    history = _random_walk_df(80)
    window = history.tail(10).copy()
    out = LogitFlowZ.apply(window.copy(), history)
    col = out["logit_flow_z_20261125"]
    assert col.dtype == np.float32
    assert len(out) == len(window)
    assert col.abs().max() <= 5.0
    assert not col.isnull().any()


def test_env_check_with_logit_flow(in_memory_feed_factory):
    from gymnasium.utils.env_checker import check_env

    from polymarket_gym.config import EnvConfig
    from polymarket_gym.env import PolymarketDirectionalEnv
    from polymarket_gym.spaces import N_WINDOW_FEATURES
    from tests.conftest import make_two_phase_bars

    cfg = EnvConfig(
        bar_size="1h", lookback=8, min_bars_per_episode=24,
        extra_features=("logit_flow_z_20261125",),
    )
    bars = make_two_phase_bars(120, open_price=0.4, close_price=0.6)
    env = PolymarketDirectionalEnv(config=cfg, feed=in_memory_feed_factory(bars, cfg=cfg))
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs["window"].shape == (8, N_WINDOW_FEATURES + 1)
    obs, *_ = env.step(2)
    assert np.isfinite(obs["window"]).all()
