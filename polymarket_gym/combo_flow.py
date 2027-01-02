"""Counts of Combos (parlays) that need this market's YES or NO, per bar.

A Combo counts once, in the bar of its first fill. Its lifetime fills and volume are known only
afterwards and are never used.
"""
from __future__ import annotations

import pandas as pd

COMBO_COLUMNS = ["combo_yes", "combo_no"]


def combo_columns(legs: pd.DataFrame, index: pd.DatetimeIndex, bar_size: str) -> pd.DataFrame:
    """Columns ``combo_yes`` and ``combo_no`` on the bars in ``index``.

    ``legs`` has one row per Combo and market: ``datetime`` of the Combo's first fill, and
    ``needs_yes``. Combos outside the bars are dropped. A bar without Combos counts 0.
    """
    assert legs["needs_yes"].isin([True, False]).all(), "leg without a side"
    bar = pd.to_datetime(legs["datetime"], utc=True).dt.floor(bar_size)
    yes = legs["needs_yes"].astype(bool)
    out = pd.DataFrame({"combo_yes": bar[yes].value_counts().reindex(index, fill_value=0),
                        "combo_no": bar[~yes].value_counts().reindex(index, fill_value=0)},
                       index=index).astype(float)
    assert len(out) == len(index), "one row per bar expected"
    return out
