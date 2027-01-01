"""How wrong were the prices of earlier events in the same question series?

Only trades before the target market was created are used. Payoffs are never read: a market
counts as decided when its own last price says so, which anyone could see at the time.
"""
from __future__ import annotations

import pandas as pd

MONTHS = ("january|february|march|april|may|june|july|august|september|october|november|december|"
          "jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec")
DAYS = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
WINDOW = pd.Timedelta("90D")
LISTING = pd.Timedelta("32h")
MIN_EARLY_TRADES = 20
DECIDED = 0.05
PRIOR = 25.0


def series_key(titles: pd.Series) -> pd.Series:
    """Title without dates and numbers, so that editions of one question share a key."""
    assert titles.notna().all(), "market without a title"
    return (titles.str.lower()
            .str.replace(rf"\b(?:{MONTHS}|{DAYS})\b", "@", regex=True)
            .str.replace(r"[0-9]+(?:[.,:][0-9]+)*(?:st|nd|rd|th|k|m|b|am|pm)?", "#", regex=True)
            .str.replace(r"[^a-z@#]+", " ", regex=True).str.strip())


def listing_prices(hourly: pd.DataFrame) -> pd.DataFrame:
    """First traded hour, and trade count and last price of the first 32 hours, per market.

    ``hourly`` has one row per traded hour: market_id, hour (its start), close, n_trades.
    """
    h = hourly.sort_values("hour", kind="stable")
    h = h.assign(first=h.groupby("market_id")["hour"].transform("min"))
    early = h[h["hour"] < h["first"] + LISTING]
    return early.groupby("market_id").agg(first=("first", "first"), early_trades=("n_trades", "sum"),
                                          p=("close", "last"))


def _pairs(targets: pd.DataFrame, priors: pd.DataFrame) -> pd.DataFrame:
    """Every (target event and cutoff, earlier market of its series) that may count."""
    pairs = targets.merge(priors, on="series", suffixes=("", "_prior"))
    return pairs[(pairs["event_id"] != pairs["event_id_prior"])
                 & (pairs["end_date"] < pairs["cutoff"])
                 & (pairs["end_date"] >= pairs["cutoff"] - WINDOW)
                 & (pairs["first"] + LISTING <= pairs["cutoff"])]


def series_bias(targets: pd.DataFrame, markets: pd.DataFrame, hourly: pd.DataFrame) -> pd.DataFrame:
    """Columns ``listing_bias`` and ``n_prior_events``, indexed like ``targets``.

    ``targets``: event_id, series, created_at. ``markets``: market_id, event_id, series, end_date.
    """
    cut = targets[["event_id", "series"]].assign(cutoff=targets["created_at"].dt.floor("1h"))
    keys = cut.drop_duplicates()
    seen = listing_prices(hourly)
    priors = markets.merge(seen[seen["early_trades"] >= MIN_EARLY_TRADES], left_on="market_id",
                           right_index=True)
    pairs = _pairs(keys, priors)
    # Last price known at the cutoff: an hour counts once it is over, so its end is the key.
    known = hourly[["market_id", "close"]].assign(known_at=hourly["hour"] + pd.Timedelta("1h"))
    pairs = pd.merge_asof(pairs.sort_values("cutoff"), known.sort_values("known_at"),
                          left_on="cutoff", right_on="known_at", by="market_id")
    assert pairs["close"].notna().all(), "earlier market without a price before the cutoff"
    done = pairs[(pairs["close"] <= DECIDED) | (pairs["close"] >= 1 - DECIDED)]
    done = done.assign(miss=done["close"] - done["p"], var=done["p"] * (1 - done["p"]))
    by = ["event_id", "series", "cutoff"]
    total = done.groupby(by).agg(miss=("miss", "sum"), var=("var", "sum"),
                                 n_prior_events=("event_id_prior", "nunique"))
    total["listing_bias"] = total["miss"] / (total["var"] + PRIOR)
    out = cut.merge(total.reset_index(), on=by, how="left").set_axis(targets.index)
    # No earlier edition means no evidence of a bias, and the prior says 0.
    out = out[["listing_bias", "n_prior_events"]].fillna(0.0)
    assert len(out) == len(targets), "one row per target expected"
    return out
