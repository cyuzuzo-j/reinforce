"""Sample neg_risk events: one traded market per event, plus all its siblings for quotes.

The traded market is drawn before trades are read. Siblings are kept whatever their outcome.
``tradable`` in markets.parquet tells the loader which markets may be played.

    PYTHONPATH=. python scripts/build_event_sample_20261227.py --split dev --out data/dev
"""
from __future__ import annotations

import argparse
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from build_sample import COLUMNS, REPO_ID, _overlapping_row_groups, select
from build_sample import parse_args as sampler_args
from huggingface_hub import HfFileSystem, hf_hub_download

logger = logging.getLogger("build_event_sample")
RELEASE = "2026-12-24"
SPLITS = {"dev": ("2025-12-01", "2026-03-31", 900), "test": ("2026-10-01", "2026-12-22", 600),
          "dev28": ("2026-03-01", "2026-06-30", 900), "test28": ("2026-07-01", "2026-09-30", 600)}
SCORED = Path("docs/daily_plans/results_20261227/scored_before.txt")


def event_markets(path: str, start: str, end: str) -> pd.DataFrame:
    """All markets of the events that qualify on facts known at listing."""
    sql = """
        WITH e AS (
            SELECT event_id FROM read_parquet(?) WHERE neg_risk = 1 GROUP BY event_id
            HAVING count(*) BETWEEN 3 AND 30 AND min(created_at) >= CAST(? AS TIMESTAMPTZ)
               AND max(end_date) < CAST(? AS TIMESTAMPTZ)
               AND date_diff('day', min(created_at), max(end_date)) BETWEEN 7 AND 45
               AND count(*) FILTER (CAST(id AS VARCHAR) IN (SELECT unnest(?))) = 0)
        SELECT m.* EXCLUDE (id), CAST(id AS VARCHAR) AS market_id
        FROM read_parquet(?) m SEMI JOIN e USING (event_id) WHERE neg_risk = 1 ORDER BY id"""
    con = duckdb.connect()
    con.execute("SET timezone = 'UTC'")
    df = con.execute(sql, [path, start, end, SCORED.read_text().split(), path]).fetch_df()
    con.close()
    df["end_date"] = pd.to_datetime(df["end_date"], utc=True)
    return df


def settle(raw: pd.Series, closed: pd.Series) -> pd.Series:
    """Snap the final quotes of closed markets to a 0/1 payoff if they are within 1 cent of it.

    For most markets that ended from mid-April to July 2026 the snapshot stores the last
    quote, such as 0.0005/0.9995, and not the payoff. An exact match would drop them.
    """
    yes = raw.str.extract(r"([0-9.]+)", expand=False).astype(float)
    done = closed.astype(bool)
    return raw.mask(done & (yes >= 0.99), "[1, 0]").mask(done & (yes <= 0.01), "[0, 1]")


def download(markets: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Trades up to each scheduled end, plus the last trade after it (needed for purging)."""
    path = f"datasets/{REPO_ID}@v{RELEASE}/{RELEASE}/quant.parquet"
    wanted, local = pa.array(markets["market_id"].tolist(), pa.string()), threading.local()
    ends = markets.set_index("market_id")["end_date"].map(pd.Timestamp.timestamp)

    def read(i: int) -> pd.DataFrame:
        if not hasattr(local, "file"):
            local.file = pq.ParquetFile(HfFileSystem().open(path, block_size=1 << 20),
                                        pre_buffer=True)
        t = local.file.read_row_group(i, columns=COLUMNS)
        df = t.filter(pc.is_in(t["market_id"].cast(pa.string()), value_set=wanted)).to_pandas()
        df["market_id"] = df["market_id"].astype(str)
        # astype: a row group without any wanted market maps to an empty string column
        late = df["timestamp"] > df["market_id"].map(ends).astype(float)
        last = df[late].sort_values("timestamp").groupby("market_id").tail(1)
        return pd.concat([df[~late], last])

    with HfFileSystem().open(path) as handle:
        meta = pq.ParquetFile(handle).metadata
    lo, hi = (pd.Timestamp(x, tz="UTC").timestamp() for x in (start, end))
    groups = _overlapping_row_groups(meta, lo, hi + 5 * 86_400)
    size = sum(meta.row_group(i).column(c).total_compressed_size for i in groups
               for c in range(meta.num_columns)
               if meta.schema.names[c] in COLUMNS)
    logger.info("reading %d of %d row groups, %.1f GB", len(groups), meta.num_row_groups,
                size / 1e9)
    with ThreadPoolExecutor(6) as pool:
        df = pd.concat(pool.map(read, groups))
    df = df.sort_values(["market_id", "block_number", "log_index"], kind="stable")
    df["datetime"] = pd.to_datetime(df["timestamp"].astype("int64"), unit="s", utc=True)
    return df[["market_id", "datetime", "price", "usd_amount", "token_amount", "side"]]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=list(SPLITS), required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub"):  # these log signed URLs
        logging.getLogger(noisy).setLevel(logging.WARNING)
    start, end, n_events = SPLITS[a.split]
    path = hf_hub_download(REPO_ID, f"{RELEASE}/markets.parquet", repo_type="dataset",
                           revision=f"v{RELEASE}")
    markets = event_markets(path, start, end)
    markets["outcome_prices"] = settle(markets["outcome_prices"], markets["closed"])
    drawn = markets.sample(frac=1.0, random_state=0).drop_duplicates("event_id")
    logger.info("%s: %d events, %d markets", a.split, len(drawn), len(markets))
    trades = download(markets, start, end)
    clean = drawn[drawn["outcome_prices"].isin(["[1, 0]", "[0, 1]"]) & (drawn["closed"] == 1)]
    logger.info("%d of %d drawn markets have a clean 0/1 payoff", len(clean), len(drawn))
    args = sampler_args(["--n-markets", str(n_events), "--min-early-trades", "20"])
    keep = select(clean, trades, args)
    events = set(markets.loc[markets["market_id"].isin(keep), "event_id"])
    markets = markets[markets["event_id"].isin(events)]
    markets = markets.assign(tradable=markets["market_id"].isin(keep))
    trades = trades[trades["market_id"].isin(markets["market_id"])]
    assert trades["price"].between(0.0, 1.0).all(), "price outside [0, 1]"
    assert markets.groupby("event_id")["tradable"].sum().eq(1).all(), "one traded per event"
    a.out.mkdir(parents=True, exist_ok=True)
    markets.to_parquet(a.out / "markets.parquet", index=False)
    trades.to_parquet(a.out / "quant_sample.parquet", index=False)
    logger.info("wrote %d events, %d markets, %d trades", len(events), len(markets), len(trades))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
