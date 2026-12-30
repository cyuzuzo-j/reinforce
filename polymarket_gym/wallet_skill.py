"""Which taker wallets had a profitable record before a market was listed?

The score of a wallet for markets created in month M uses trades of the ``WINDOW_MONTHS``
calendar months before M (UTC) and nothing later. Positions are marked at the last price traded
before M, so no stored resolution is read. See ``docs/daily_plans/plan_20261230.md``.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

WINDOW_MONTHS = 2
MIN_EVENTS = 20
MIN_T = 2.0
PRICE_BAND = (0.05, 0.95)
SKILL_COLUMNS = ["taker_net_tokens", "skilled_net_tokens", "placebo_net_tokens"]

_FLOWS = f"""
    SELECT CAST(date_trunc('month', make_timestamp(CAST(timestamp AS BIGINT) * 1000000)) AS DATE)
             AS month, market_id, hash(taker) AS wallet,
           sum(CASE side WHEN 'BUY' THEN token_amount ELSE -token_amount END) AS net,
           sum(CASE side WHEN 'BUY' THEN token_amount ELSE -token_amount END * price) AS cost,
           sum(token_amount) AS gross
    FROM trades WHERE price BETWEEN {PRICE_BAND[0]} AND {PRICE_BAND[1]} GROUP BY ALL"""
_LAST = """
    SELECT CAST(date_trunc('month', make_timestamp(CAST(timestamp AS BIGINT) * 1000000)) AS DATE)
             AS month, market_id,
           max(block_number * 1000000 + log_index) AS seq,
           arg_max(price, block_number * 1000000 + log_index) AS price
    FROM trades GROUP BY ALL"""


def monthly_tables(con: duckdb.DuckDBPyConnection, trades) -> tuple:
    """Reduce raw trades to additive (month, market, wallet) flows and last prices."""
    con.register("trades", trades)
    return con.sql(_FLOWS).to_arrow_table(), con.sql(_LAST).to_arrow_table()


def wallet_scores(con: duckdb.DuckDBPyConnection, flows, last, month: pd.Timestamp,
                  n_months: int = WINDOW_MONTHS) -> pd.DataFrame:
    """Score per wallet from the ``n_months`` before ``month``: n_events, mean_r, t.

    ``flows`` and ``last`` are (possibly split) outputs of ``monthly_tables``, and ``flows``
    also has an ``event_id``.
    """
    con.register("flows", flows)
    con.register("last", last)
    end = pd.Timestamp(month).tz_localize(None).normalize().replace(day=1)
    span = [(end - pd.DateOffset(months=n_months)).date(), end.date()]
    df = con.execute("""
        WITH mark AS (SELECT market_id, arg_max(price, seq) AS price FROM last
                      WHERE month >= $1 AND month < $2 GROUP BY 1),
        event AS (SELECT wallet, event_id, sum(net * mark.price - cost) / sum(gross) AS r
                  FROM flows JOIN mark USING (market_id)
                  WHERE month >= $1 AND month < $2 GROUP BY ALL HAVING sum(gross) > 0)
        SELECT wallet, count(*) AS n_events, avg(r) AS mean_r, stddev_samp(r) AS sd
        FROM event GROUP BY 1 HAVING count(*) >= 2""", span).fetch_df()
    se = df["sd"] / np.sqrt(df["n_events"])
    # A wallet with identical results everywhere has no measurable error: treat as unproven.
    df["t"] = (df["mean_r"] / se.where(se > 1e-12)).fillna(0.0)
    assert not df["t"].isna().any(), "undefined score"
    assert df["wallet"].is_unique, "wallet scored twice"
    return df.drop(columns="sd")


def classify(scores: pd.DataFrame) -> pd.Series:
    """2: skilled. 1: enough events but not skilled (placebo). Others are left out."""
    rated = scores[scores["n_events"] >= MIN_EVENTS].set_index("wallet")
    return (rated["t"] >= MIN_T).astype(np.int8) + np.int8(1)


def skill_columns(index: pd.DatetimeIndex, bar_size: str, trades: pd.DataFrame,
                  end_date: pd.Timestamp) -> pd.DataFrame:
    """Net tokens bought by all, skilled and placebo takers in each bar (YES view).

    Row t uses trades of bar t only. All columns are NaN if the trades carry no ``side`` or
    ``taker_class``: unknown is not zero.
    """
    if not {"side", "taker_class"} <= set(trades.columns):
        return pd.DataFrame(np.nan, index=index, columns=SKILL_COLUMNS)
    if not trades["side"].isin(["BUY", "SELL"]).all():
        raise ValueError("side must be BUY or SELL on every trade")
    if not trades["taker_class"].isin([0, 1, 2]).all():
        raise ValueError("taker_class must be 0, 1 or 2 on every trade")
    # The same cut as ``build_bars``: trades after the scheduled end are not in any bar.
    t = trades[pd.to_datetime(trades["datetime"], utc=True) <= end_date]
    bar = (pd.to_datetime(t["datetime"], utc=True) - index[0]) // pd.Timedelta(bar_size)
    assert bar.between(0, len(index) - 1).all(), "trade outside the bars"
    net = np.where(t["side"] == "BUY", 1.0, -1.0) * t["token_amount"].abs()
    parts = {"taker_net_tokens": net, "skilled_net_tokens": net * (t["taker_class"] == 2),
             "placebo_net_tokens": net * (t["taker_class"] == 1)}
    out = pd.DataFrame(parts, index=t.index).groupby(bar).sum()
    # Bars without trades really had zero flow, so 0 is exact and nothing is carried forward.
    return out.reindex(range(len(index)), fill_value=0.0).set_axis(index)
