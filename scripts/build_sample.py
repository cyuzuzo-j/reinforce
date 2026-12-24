"""Build a small local sample of the SII-WANGZJ Polymarket dataset.

Markets are chosen without looking at how they turned out:
  1. Keep markets that have a clean YES/NO resolution and whose *scheduled* life
     falls inside the date range and duration limits. Draw a random sample.
  2. Read only the needed columns and row groups of quant.parquet.
  3. Keep markets with enough trades in their first bars, i.e. before an episode
     starts. Lifetime volume is not used: it is only known after the fact.
  4. Drop markets that end before an episode could start (lookback + 1 bars).
     A larger minimum would select on survival, which is unknown live.

    python scripts/build_sample.py --n-markets 400 --out data/

Output: <out>/markets.parquet and <out>/quant_sample.parquet for MarketLoader.
"""
from __future__ import annotations

import argparse
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download

from polymarket_gym.data import build_bars

logger = logging.getLogger("build_sample")

REPO_ID = "SII-WANGZJ/Polymarket_data"
COLUMNS = ["timestamp", "block_number", "log_index", "market_id", "price",
           "usd_amount", "token_amount", "side"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-markets", type=int, default=400, help="markets to keep")
    p.add_argument("--pool", type=int, default=4000, help="random candidates to download")
    p.add_argument("--start", default="2024-01-01", help="earliest creation date")
    p.add_argument("--end", default="2025-09-30", help="latest scheduled end date")
    p.add_argument("--min-days", type=int, default=7, help="shortest scheduled life")
    p.add_argument("--max-days", type=int, default=120, help="longest scheduled life")
    p.add_argument("--early-hours", type=int, default=32, help="activity check window")
    p.add_argument("--min-early-trades", type=int, default=50)
    p.add_argument("--min-bars", type=int, default=33, help="keep at lookback + 1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--release", default="2026-12-23", help="dataset release (tag and folder)")
    p.add_argument("--out", type=Path, default=Path("data"))
    return p.parse_args(argv)


def candidate_markets(path: str, a: argparse.Namespace) -> pd.DataFrame:
    """Random resolved markets, filtered on facts known when they were created."""
    sql = """
        SELECT * REPLACE (CAST(id AS VARCHAR) AS id) FROM read_parquet(?)
        WHERE closed = 1
          AND replace(replace(outcome_prices, '''', ''), '"', '') IN ('[1, 0]', '[0, 1]')
          AND created_at >= CAST(? AS TIMESTAMPTZ) AND end_date < CAST(? AS TIMESTAMPTZ)
          AND date_diff('day', created_at, end_date) BETWEEN ? AND ?
        ORDER BY id
    """
    con = duckdb.connect()
    con.execute("SET timezone = 'UTC'")
    df = con.execute(sql, [path, a.start, a.end, a.min_days, a.max_days]).fetch_df()
    con.close()
    pool = df.sample(n=min(a.pool, len(df)), random_state=a.seed)
    return pool.rename(columns={"id": "market_id"})


def _overlapping_row_groups(meta: pq.FileMetaData, start: float, end: float) -> list[int]:
    col = meta.schema.names.index("timestamp")
    stats = [meta.row_group(i).column(col).statistics for i in range(meta.num_row_groups)]
    return [i for i, s in enumerate(stats) if s is None or (s.max >= start and s.min < end)]


def download_trades(ids: list[str], a: argparse.Namespace) -> pd.DataFrame:
    """Read the row groups covering the date range, keeping only ``ids``."""
    path = f"datasets/{REPO_ID}@v{a.release}/{a.release}/quant.parquet"
    wanted, local = pa.array(ids, pa.string()), threading.local()

    def read(i: int) -> pa.Table:
        if not hasattr(local, "file"):
            handle = HfFileSystem().open(path, block_size=1 << 20)
            local.file = pq.ParquetFile(handle, pre_buffer=True)
        t = local.file.read_row_group(i, columns=COLUMNS)
        t = t.filter(pc.is_in(t["market_id"].cast(pa.string()), value_set=wanted))
        for name in ("market_id", "side"):  # repeated strings: keep large pools in memory
            codes = t[name].cast(pa.string()).dictionary_encode()
            t = t.set_column(t.schema.get_field_index(name), name, codes)
        return t

    with HfFileSystem().open(path) as handle:
        meta = pq.ParquetFile(handle).metadata
    # Trading can run past the scheduled end; the split needs those trades to know
    # when a market really finished.
    start, end = (pd.Timestamp(x, tz="UTC").timestamp() for x in (a.start, a.end))
    groups = _overlapping_row_groups(meta, start, end + 30 * 86_400)
    logger.info("reading %d of %d row groups", len(groups), meta.num_row_groups)
    with ThreadPoolExecutor(6) as pool:
        df = pa.concat_tables(pool.map(read, groups)).unify_dictionaries().to_pandas()
    df = df.sort_values(["market_id", "block_number", "log_index"], kind="stable")
    df["datetime"] = pd.to_datetime(df["timestamp"].astype("int64"), unit="s", utc=True)
    return df[["market_id", "datetime", "price", "usd_amount", "token_amount", "side"]]


def select(markets: pd.DataFrame, trades: pd.DataFrame, a: argparse.Namespace) -> list[str]:
    """Early-activity filter, then the env's minimum episode length."""
    first = trades.groupby("market_id")["datetime"].transform("min")
    early = trades["datetime"] < first + pd.Timedelta(hours=a.early_hours)
    counts = trades.loc[early].groupby("market_id").size()
    active = set(counts.index[counts >= a.min_early_trades])
    ends = markets.set_index("market_id")["end_date"]
    groups = dict(list(trades[trades["market_id"].isin(active)].groupby("market_id")))
    ordered = [m for m in markets["market_id"] if m in active]  # still in random order
    keep = [m for m in ordered if len(build_bars(groups[m], "1h", ends[m])) >= a.min_bars]
    logger.info("%d candidates, %d active early, %d dropped for < %d bars",
                len(markets), len(ordered), len(ordered) - len(keep), a.min_bars)
    return keep[: a.n_markets]


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub"):  # these log signed URLs
        logging.getLogger(noisy).setLevel(logging.WARNING)
    t0 = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(REPO_ID, f"{a.release}/markets.parquet", repo_type="dataset",
                           revision=f"v{a.release}")
    markets = candidate_markets(path, a)
    trades = download_trades(markets["market_id"].tolist(), a)
    keep = select(markets, trades, a)
    if not keep:
        logger.error("no eligible markets after filtering")
        return 2
    markets = markets[markets["market_id"].isin(keep)]
    trades = trades[trades["market_id"].isin(keep)].astype({"market_id": str, "side": str})
    assert trades["price"].between(0.0, 1.0).all(), "price outside [0, 1]"
    assert not trades.isna().any().any(), "NaN in trades"
    markets.to_parquet(a.out / "markets.parquet", index=False)
    trades.to_parquet(a.out / "quant_sample.parquet", index=False)
    logger.info("wrote %d markets, %d trades to %s in %.0fs", len(markets), len(trades),
                a.out, time.monotonic() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
