from __future__ import annotations

import numpy as np
import pandas as pd
from gymnasium import spaces

from polymarket_gym.config import EnvConfig
from polymarket_gym.features.base import apply_features
from polymarket_gym.features.registry import build as build_features
from polymarket_gym.feed import Bar

WINDOW_FEATURES = (
    "close",
    "log_return",
    "volume_usd_z",
    "volume_tokens_z",
    "n_trades_z",
    "hl_range",
    "rv",
)
N_WINDOW_FEATURES = len(WINDOW_FEATURES)

SCALAR_FEATURES = (
    "position_frac",
    "cash_frac",
    "portfolio_value_norm",
    "time_to_resolution_frac",
)
N_SCALAR_FEATURES = len(SCALAR_FEATURES)


def n_window_features(cfg: EnvConfig) -> int:
    return N_WINDOW_FEATURES + len(cfg.extra_features)


def build_observation_space(cfg: EnvConfig) -> spaces.Dict:
    return spaces.Dict(
        {
            "window": spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(cfg.lookback, n_window_features(cfg)),
                dtype=np.float32,
            ),
            "scalars": spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(N_SCALAR_FEATURES,),
                dtype=np.float32,
            ),
        }
    )


def _causal_zscore(values: np.ndarray) -> np.ndarray:
    """Z-score using stats computed only from the window itself (no episode-wide foresight)."""
    if values.size == 0:
        return values
    mean = float(values.mean())
    std = float(values.std())
    if std < 1e-9:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - mean) / std).astype(np.float32)


def _window_from_history(
    history: list[Bar], cfg: EnvConfig, scheduled_end: pd.Timestamp | None = None
) -> np.ndarray:
    n = cfg.lookback
    if len(history) < n:
        raise ValueError(
            f"history has {len(history)} bars, need at least lookback={n}"
        )
    window = history[-n:]
    closes = np.array([b.close for b in window], dtype=np.float64)
    prev_close = history[-n - 1].close if len(history) > n else window[0].close
    closes_for_ret = np.concatenate(([prev_close], closes))
    log_ret = np.log(closes_for_ret[1:]) - np.log(closes_for_ret[:-1])

    vol_usd = np.array([b.volume_usd for b in window], dtype=np.float64)
    vol_tok = np.array([b.volume_tokens for b in window], dtype=np.float64)
    n_trades = np.array([b.n_trades for b in window], dtype=np.float64)
    hl_range = np.array([b.hl_range for b in window], dtype=np.float64)
    rv = np.array([b.rv for b in window], dtype=np.float64)

    out = np.stack(
        [
            closes.astype(np.float32),
            log_ret.astype(np.float32),
            _causal_zscore(vol_usd),
            _causal_zscore(vol_tok),
            _causal_zscore(n_trades),
            hl_range.astype(np.float32),
            rv.astype(np.float32),
        ],
        axis=1,
    ).astype(np.float32)

    if cfg.extra_features:
        extra = _extra_features_block(history, cfg, scheduled_end)
        out = np.concatenate([out, extra], axis=1)
    return out


def _history_to_df(history: list[Bar]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": [b.open for b in history],
            "high": [b.high for b in history],
            "low": [b.low for b in history],
            "close": [b.close for b in history],
            "volume_usd": [b.volume_usd for b in history],
            "volume_tokens": [b.volume_tokens for b in history],
            "n_trades": [b.n_trades for b in history],
            "hl_range": [b.hl_range for b in history],
            "rv": [b.rv for b in history],
        },
        index=pd.Index([b.ts for b in history], name="ts"),
    )


def _hours_to_end(
    index: pd.Index, scheduled_end: pd.Timestamp | None, bar_size: str
) -> np.ndarray:
    """Hours from the close of each bar to the scheduled end; NaN without a schedule."""
    if scheduled_end is None or pd.isna(scheduled_end):
        return np.full(len(index), np.nan)
    closes = pd.DatetimeIndex(index) + pd.Timedelta(bar_size)
    left = (scheduled_end - closes) / pd.Timedelta("1h")
    return np.maximum(np.asarray(left, dtype=np.float64), 0.0)


def _extra_features_block(
    history: list[Bar], cfg: EnvConfig, scheduled_end: pd.Timestamp | None = None
) -> np.ndarray:
    pipeline = build_features(list(cfg.extra_features))
    # A feature may declare how many bars before the window it reads. If all do, the
    # rest of the history is not converted, which is most of the cost of a step.
    before = [getattr(f, "history_bars", None) for f in pipeline]
    if None not in before:
        history = history[-(cfg.lookback + max(before)) :]
    history_df = _history_to_df(history)
    history_df["hours_to_end"] = _hours_to_end(history_df.index, scheduled_end, cfg.bar_size)
    window_df = history_df.tail(cfg.lookback)
    enriched = apply_features(pipeline, window_df, history_df)
    cols = list(cfg.extra_features)
    missing = [c for c in cols if c not in enriched.columns]
    if missing:
        raise ValueError(
            f"feature pipeline did not produce expected columns {missing}; "
            f"got {list(enriched.columns)}"
        )
    return enriched.loc[:, cols].to_numpy(dtype=np.float32, copy=True)


def scheduled_time_remaining(
    history: list[Bar], scheduled_end: pd.Timestamp, cfg: EnvConfig
) -> float:
    """Share of the scheduled life still ahead, using only what is known live.

    The market's *scheduled* end is public from the start. The number of bars
    that will eventually trade is not: many markets resolve days early, so
    counting down to the last trade would reveal the resolution time.
    """
    now = history[-1].ts + pd.Timedelta(cfg.bar_size)  # the last bar has closed
    total = (scheduled_end - history[0].ts).total_seconds()
    if total <= 0.0:
        return 0.0
    return float(np.clip((scheduled_end - now).total_seconds() / total, 0.0, 1.0))


def pack_observation(
    history: list[Bar],
    *,
    position_tokens: float,
    cash: float,
    portfolio_value: float,
    scheduled_end: pd.Timestamp,
    cfg: EnvConfig,
) -> dict:
    window = _window_from_history(history, cfg, scheduled_end)
    position_frac = 1.0 if position_tokens > 0.0 else 0.0
    cash_frac = float(cash / cfg.initial_cash) if cfg.initial_cash > 0 else 0.0
    pv_norm = float(portfolio_value / cfg.initial_cash) if cfg.initial_cash > 0 else 0.0
    t_remaining = scheduled_time_remaining(history, scheduled_end, cfg)
    scalars = np.array(
        [position_frac, cash_frac, pv_norm, t_remaining], dtype=np.float32
    )
    return {"window": window, "scalars": scalars}
