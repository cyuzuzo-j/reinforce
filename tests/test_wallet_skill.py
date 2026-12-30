"""Tests for the taker record that labels wallets before a market is created."""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from polymarket_gym.wallet_skill import classify, monthly_tables, wallet_scores

CUTOFF = pd.Timestamp("2026-06-01", tz="UTC")


def _raw(seed: int = 0, n: int = 40_000) -> pd.DataFrame:
    """Trades of 100 markets, March to July. Wallets 0-4 buy before rises and sell before falls."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-03-01", tz="UTC").timestamp()
    end = pd.Timestamp("2026-08-01", tz="UTC").timestamp()
    ts = np.sort(rng.integers(int(start), int(end), n))
    market, wallet = rng.integers(0, 100, n), rng.integers(0, 60, n)
    drift = np.where(market % 2 == 0, 1, -1)
    price = 0.5 + drift * 0.35 * (ts - start) / (end - start) + rng.normal(0, 0.02, n)
    informed = np.where(drift > 0, "BUY", "SELL")
    side = np.where(wallet < 5, informed, rng.choice(["BUY", "SELL"], n))
    return pd.DataFrame({"timestamp": ts, "block_number": np.arange(n) + 1_000, "log_index": 1,
                         "market_id": market.astype(str), "price": price.clip(0.01, 0.99),
                         "token_amount": rng.lognormal(2, 1, n), "side": side,
                         "taker": [f"0x{w}" for w in wallet]})


def _scores(raw: pd.DataFrame, month=CUTOFF, parts: int = 1) -> pd.DataFrame:
    con = duckdb.connect()
    chunk = np.arange(len(raw)) * parts // max(len(raw), 1)
    tables = [monthly_tables(con, pa.Table.from_pandas(g, preserve_index=False))
              for _, g in raw.groupby(chunk)]
    flows = pa.concat_tables([f for f, _ in tables]).to_pandas()
    flows["event_id"] = (flows["market_id"].astype(int) // 2).astype(str)
    last = pa.concat_tables([x for _, x in tables])
    names = con.execute("SELECT DISTINCT taker, hash(taker) AS wallet FROM raw").fetch_df()
    out = wallet_scores(con, flows, last, month).merge(names, on="wallet")
    con.close()
    return out.set_index("taker").sort_index()


def _same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return a.index.equals(b.index) and np.allclose(a[["n_events", "t"]], b[["n_events", "t"]])


def _future_changes_scores(score) -> bool:
    raw = _raw()
    later = raw["timestamp"] >= CUTOFF.timestamp()
    assert 0 < later.sum() < len(raw)
    changed = raw.copy()
    changed.loc[later, "price"] = 1.0 - changed.loc[later, "price"]
    changed.loc[later, ["side", "token_amount"]] = ["BUY", 9_999.0]
    full = score(raw)
    return not all(_same(full, score(x)) for x in (changed, raw[~later]))


def test_trades_from_the_creation_month_on_never_change_a_score():
    assert not _future_changes_scores(_scores)


def test_perturbation_check_catches_a_score_that_reads_the_creation_month():
    assert _future_changes_scores(lambda raw: _scores(raw, CUTOFF + pd.DateOffset(months=1)))


def test_trades_before_the_window_are_not_used():
    raw = _raw()
    start = (CUTOFF - pd.DateOffset(months=2)).timestamp()
    assert _same(_scores(raw), _scores(raw[raw["timestamp"] >= start]))


def test_finds_the_informed_wallets_only():
    kind = classify(_scores(_raw()).reset_index().rename(columns={"wallet": "h"})
                    .rename(columns={"taker": "wallet"}))
    assert (kind[[f"0x{w}" for w in range(5)]] == 2).all()
    assert (kind == 2).sum() <= 5 + 6  # 55 wallets trade at random, about 2 % pass by luck


def test_result_does_not_depend_on_how_trades_are_split():
    assert _same(_scores(_raw()), _scores(_raw(), parts=7))


def test_score_by_hand():
    """Two events. Wallet a gains 0.2 per token in the first and loses 0.1 in the second."""
    rows = [("2026-04-10", "0", 0.40, 10, "BUY", "a"), ("2026-05-30", "0", 0.60, 1, "BUY", "b"),
            ("2026-05-02", "2", 0.50, 30, "SELL", "a"), ("2026-05-31", "2", 0.60, 1, "BUY", "b"),
            ("2026-05-05", "2", 0.97, 99, "BUY", "a"),  # outside the price band
            ("2026-06-01", "0", 0.10, 50, "BUY", "a")]  # first second of the creation month
    raw = pd.DataFrame(rows, columns=["day", "market_id", "price", "token_amount", "side",
                                      "taker"])
    raw["timestamp"] = [int(pd.Timestamp(d, tz="UTC").timestamp()) for d in raw.pop("day")]
    raw = raw.sort_values("timestamp").assign(block_number=range(6), log_index=0)
    got = _scores(raw).loc["a"]
    r = np.array([0.2, -0.1])
    assert got["n_events"] == 2
    assert got["mean_r"] == pytest.approx(r.mean())
    assert got["t"] == pytest.approx(r.mean() / (r.std(ddof=1) / np.sqrt(2)))


def test_too_few_events_is_neither_skilled_nor_placebo():
    scores = pd.DataFrame({"wallet": [1, 2, 3], "n_events": [19, 20, 20], "t": [9.0, 2.0, 1.99]})
    assert classify(scores).to_dict() == {2: 2, 3: 1}
