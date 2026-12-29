"""Per-bar taker flow of one market, and the part that comes from returning wallets."""
from __future__ import annotations

import numpy as np
import pandas as pd

WALLET_COLUMNS = ["taker_net_tokens", "repeat_net_tokens"]
MEMORY_BARS = 24


def wallet_columns(index: pd.DatetimeIndex, bar_size: str, trades: pd.DataFrame,
                   end_date: pd.Timestamp) -> pd.DataFrame:
    """Net tokens bought by takers in each bar of ``index`` (YES view, buys minus sells).

    ``repeat_net_tokens`` counts a wallet's net only if the same wallet had a net of the same
    sign in one of the ``MEMORY_BARS`` bars before. Row t uses trades of bars up to t only.
    Both columns are NaN if the trades carry no ``side`` or ``taker``: unknown is not zero.
    """
    if not {"side", "taker"} <= set(trades.columns):
        return pd.DataFrame(np.nan, index=index, columns=WALLET_COLUMNS)
    if not trades["side"].isin(["BUY", "SELL"]).all():
        raise ValueError("side must be BUY or SELL on every trade")
    # The same cut as ``build_bars``: trades after the scheduled end are not in any bar.
    t = trades[pd.to_datetime(trades["datetime"], utc=True) <= end_date]
    bar = (pd.to_datetime(t["datetime"], utc=True) - index[0]) // pd.Timedelta(bar_size)
    signed = np.where(t["side"] == "BUY", 1.0, -1.0) * t["token_amount"].abs()
    net = signed.groupby([t["taker"].rename("taker"), bar.rename("bar")]).sum()
    net = net[net.abs() > 1e-9].rename("net").reset_index()
    assert net["bar"].between(0, len(index) - 1).all(), "trade outside the bars"
    # Rows are sorted by wallet and bar, so diff is the gap to the wallet's previous bar on
    # the same side. The first one has no gap (NaN) and compares as False: not a repeat.
    gap = net["bar"].groupby([net["taker"], np.sign(net["net"])]).diff()
    net["repeat"] = net["net"].where(gap <= MEMORY_BARS, 0.0)
    out = net.groupby("bar")[["net", "repeat"]].sum()
    # Bars without trades really had zero flow, so 0 is exact and nothing is carried forward.
    out = out.reindex(range(len(index)), fill_value=0.0)
    return out.set_axis(index).set_axis(WALLET_COLUMNS, axis=1)
