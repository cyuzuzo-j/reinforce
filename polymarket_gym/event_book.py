"""Last known YES prices of the sibling markets of an event, aligned to one market's bars."""
from __future__ import annotations

import numpy as np
import pandas as pd

EVENT_COLUMNS = ["event_sum_others", "event_age"]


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


def event_columns(
    index: pd.DatetimeIndex,
    bar_size: str,
    own: pd.DataFrame,
    siblings: list[tuple[pd.Timestamp, pd.DataFrame]],
) -> pd.DataFrame:
    """``event_sum_others`` and ``event_age`` for every bar in ``index``.

    ``siblings`` holds (creation time, trades sorted by time). A sibling counts from its
    creation. Until each counted sibling has traded, the sum is NaN and the age infinite.
    ``event_age`` is in hours and includes the market's own last trade.
    """
    closes = index + pd.Timedelta(bar_size)
    total = np.zeros(len(index)) if siblings else np.full(len(index), np.nan)
    age = _last_trade(own, closes)[1] if siblings else np.full(len(index), np.inf)
    for created, trades in siblings:
        price, hours = _last_trade(trades, closes)
        listed = np.asarray(created < closes)
        total += np.where(listed, price, 0.0)
        age = np.maximum(age, np.where(listed, hours, 0.0))
    return pd.DataFrame({"event_sum_others": total, "event_age": age}, index=index)
