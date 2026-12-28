"""Last known YES prices of the sibling markets of an event, aligned to one market's bars."""
from __future__ import annotations

import numpy as np
import pandas as pd

EVENT_COLUMNS = ["event_sum_others", "event_age", "event_move"]


def _last_trade(trades: pd.DataFrame, closes: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Price of the last trade strictly before each close (NaN if none), and full hours since."""
    if trades.empty:
        return np.full(len(closes), np.nan), np.full(len(closes), np.inf)
    times = pd.DatetimeIndex(trades["datetime"])
    pos = times.searchsorted(closes, side="left") - 1
    seen, at = pos >= 0, np.maximum(pos, 0)
    hours = np.floor(np.asarray((closes - times[at]) / pd.Timedelta("1h"), dtype=float))
    price = trades["price"].to_numpy(dtype=float)[at]
    return np.where(seen, price, np.nan), np.where(seen, hours, np.inf)


def _move_since_own_trade(
    own: pd.DataFrame, siblings: list[tuple[pd.Timestamp, pd.DataFrame]], closes: pd.DatetimeIndex
) -> np.ndarray:
    """Summed change of sibling prices between the market's own last trade and each close.

    A sibling that had not traded before that own trade adds 0, because its change is unknown.
    """
    move = np.zeros(len(closes))
    if own.empty:
        return move
    times = pd.DatetimeIndex(own["datetime"])
    pos = times.searchsorted(closes, side="left") - 1
    since = times[np.maximum(pos, 0)]
    for _, trades in siblings:
        change = _last_trade(trades, closes)[0] - _last_trade(trades, since)[0]
        move += np.nan_to_num(change)
    return np.where(pos >= 0, move, 0.0)


def event_columns(
    index: pd.DatetimeIndex,
    bar_size: str,
    own: pd.DataFrame,
    siblings: list[tuple[pd.Timestamp, pd.DataFrame]],
) -> pd.DataFrame:
    """``EVENT_COLUMNS`` for every bar in ``index``.

    ``siblings`` holds (creation time, trades sorted by time). A sibling counts from its
    creation. Until each counted sibling has traded, the sum is NaN and the age infinite.
    ``event_age`` is in hours and includes the market's own last trade. ``event_move`` is
    the siblings' summed price change since that trade.
    """
    closes = index + pd.Timedelta(bar_size)
    total = np.zeros(len(index)) if siblings else np.full(len(index), np.nan)
    age = _last_trade(own, closes)[1] if siblings else np.full(len(index), np.inf)
    for created, trades in siblings:
        price, hours = _last_trade(trades, closes)
        listed = np.asarray(created < closes)
        total += np.where(listed, price, 0.0)
        age = np.maximum(age, np.where(listed, hours, 0.0))
    move = _move_since_own_trade(own, siblings, closes)
    return pd.DataFrame(
        {"event_sum_others": total, "event_age": age, "event_move": move}, index=index)
