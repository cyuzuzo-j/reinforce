"""Size and entry price of the positions that are still open, rebuilt from every fill.

Selling YES and buying NO have the same payoff, so each wallet has one signed YES position.
Splits, merges and transfers of tokens happen outside the order book and are not seen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

POSITION_COLUMNS = ["open_tokens", "open_cost"]
WALLETS = {"side", "maker_id", "taker_id"}


def _legs(trades: pd.DataFrame) -> pd.DataFrame:
    """Two rows per trade in chain order: the taker's change in position and the maker's."""
    n = len(trades)
    signed = np.where(trades["side"] == "BUY", 1.0, -1.0) * trades["token_amount"].abs()
    qty = np.concatenate([signed, -signed])
    return pd.DataFrame({
        "wallet": np.concatenate([trades["taker_id"], trades["maker_id"]]),
        "bought": np.maximum(qty, 0.0), "sold": np.maximum(-qty, 0.0),
        "price": np.tile(trades["price"].to_numpy(dtype=float), 2),
        "bar": np.tile(trades["bar"].to_numpy(), 2),
    }).iloc[np.argsort(np.tile(np.arange(n), 2), kind="stable")]


def position_columns(index: pd.DatetimeIndex, bar_size: str, trades: pd.DataFrame,
                     end_date: pd.Timestamp) -> pd.DataFrame:
    """Open positions at the end of each bar, from the trades up to that moment.

    ``open_tokens`` is the sum of |net YES tokens| over wallets. ``open_cost`` weights each by
    the wallet's average price of buys (if it is net long) or of sales (if net short). Both are
    NaN if the trades carry no wallets: unknown is not zero.
    """
    if not WALLETS <= set(trades.columns):
        return pd.DataFrame(np.nan, index=index, columns=POSITION_COLUMNS)
    if not trades["side"].isin(["BUY", "SELL"]).all():
        raise ValueError("side must be BUY or SELL on every trade")
    # The same cut as ``build_bars``: trades after the scheduled end are not in any bar.
    when = pd.to_datetime(trades["datetime"], utc=True)
    t = trades[when <= end_date].assign(bar=(when - index[0]) // pd.Timedelta(bar_size))
    assert t["bar"].between(0, len(index) - 1).all(), "trade outside the bars"
    legs = _legs(t.sort_values("bar", kind="stable"))
    legs["bought_usd"] = legs["bought"] * legs["price"]
    legs["sold_usd"] = legs["sold"] * legs["price"]
    run = legs.groupby("wallet")[["bought", "sold", "bought_usd", "sold_usd"]].cumsum()
    net = run["bought"] - run["sold"]
    long = net > 0
    tokens = run["bought"].where(long, run["sold"])
    usd = run["bought_usd"].where(long, run["sold_usd"])
    held = net.abs()
    # A wallet with net != 0 has traded on that side, so ``tokens`` is 0 only where held is 0.
    state = pd.DataFrame({"open_tokens": held,
                          "open_cost": held * (usd / tokens.where(tokens > 0)).fillna(0.0)})
    # Market totals: add up how much each fill changed its own wallet's position.
    before = state.groupby(legs["wallet"]).shift(1).fillna(0.0)
    total = (state - before).groupby(legs["bar"]).sum().reindex(range(len(index)), fill_value=0.0)
    out = total.cumsum().clip(lower=0.0).set_axis(index)  # clip: rounding when all are flat
    assert not out.isna().any().any(), "undefined open positions"
    return out
