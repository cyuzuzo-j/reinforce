"""Sample random markets, one per event, and keep the taker's side and wallet of each trade.

The market of an event is drawn before trades are read. Wallets become integer codes, because
only "same wallet or not" is used.

    PYTHONPATH=. python scripts/build_wallet_sample_20261229.py --split dev --out data/dev29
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

logger = logging.getLogger("build_wallet_sample")
RELEASE = "2026-12-24"
SPLITS = {"dev": ("2026-06-01", "2026-10-01", 1200), "test": ("2026-10-01", "2026-12-22", 600)}
SCORED = Path("docs/daily_plans/results_20261229/scored_before.txt")
READ = [*COLUMNS, "taker"]
KEEP = ["market_id", "datetime", "price", "usd_amount", "token_amount", "side", "taker"]


def settle(raw: pd.Series, closed: pd.Series) -> pd.Series:
    """Snap final quotes of closed markets to a 0/1 payoff if within 1 cent of it.

    From the 2026-12-28 run: for many markets the snapshot stores the last quote.
    """
    yes = raw.str.extract(r"([0-9.]+)", expand=False).astype(float)
    done = closed.astype(bool)
    return raw.mask(done & (yes >= 0.99), "[1, 0]").mask(done & (yes <= 0.01), "[0, 1]")


def draw_markets(path: str, start: str, end: str) -> pd.DataFrame:
    """One random market per event, using only facts known at listing."""
    sql = """
        WITH seen AS (SELECT DISTINCT event_id FROM read_parquet(?)
                      WHERE CAST(id AS VARCHAR) IN (SELECT unnest(?)))
        SELECT m.* EXCLUDE (id), CAST(id AS VARCHAR) AS market_id
        FROM read_parquet(?) m ANTI JOIN seen USING (event_id)
        WHERE created_at >= CAST(? AS TIMESTAMPTZ) AND end_date < CAST(? AS TIMESTAMPTZ)
          AND date_diff('day', created_at, end_date) BETWEEN 7 AND 45 AND event_id IS NOT NULL
        ORDER BY id"""
    con = duckdb.connect()
    con.execute("SET timezone = 'UTC'")
    df = con.execute(sql, [path, SCORED.read_text().split(), path, start, end]).fetch_df()
    con.close()
    df["end_date"] = pd.to_datetime(df["end_date"], utc=True)
    return df.sample(frac=1.0, random_state=0).drop_duplicates("event_id")


def download(markets: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Trades up to each scheduled end, plus the last trade after it (needed for purging)."""
    path = f"datasets/{REPO_ID}@v{RELEASE}/{RELEASE}/quant.parquet"
    wanted, local = pa.array(markets["market_id"].tolist(), pa.string()), threading.local()
    ends = markets.set_index("market_id")["end_date"].map(pd.Timestamp.timestamp)

    def read(i: int) -> pd.DataFrame:
        if not hasattr(local, "file"):
            local.file = pq.ParquetFile(HfFileSystem().open(path, block_size=1 << 20),
                                        pre_buffer=True)
        t = local.file.read_row_group(i, columns=READ)
        df = t.filter(pc.is_in(t["market_id"].cast(pa.string()), value_set=wanted)).to_pandas()
        df["market_id"] = df["market_id"].astype(str)
        late = df["timestamp"] > df["market_id"].map(ends).astype(float)
        last = df[late].sort_values("timestamp").groupby("market_id").tail(1)
        return pd.concat([df[~late], last])

    with HfFileSystem().open(path) as handle:
        meta = pq.ParquetFile(handle).metadata
    lo, hi = (pd.Timestamp(x, tz="UTC").timestamp() for x in (start, end))
    groups = _overlapping_row_groups(meta, lo, hi + 5 * 86_400)
    logger.info("reading %d of %d row groups", len(groups), meta.num_row_groups)
    with ThreadPoolExecutor(8) as pool:
        df = pd.concat(pool.map(read, groups))
    df = df.sort_values(["market_id", "block_number", "log_index"], kind="stable")
    df["datetime"] = pd.to_datetime(df["timestamp"].astype("int64"), unit="s", utc=True)
    return df[KEEP]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=list(SPLITS), required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub"):  # these log signed URLs
        logging.getLogger(noisy).setLevel(logging.WARNING)
    start, end, n_markets = SPLITS[a.split]
    path = hf_hub_download(REPO_ID, f"{RELEASE}/markets.parquet", repo_type="dataset",
                           revision=f"v{RELEASE}")
    drawn = draw_markets(path, start, end)
    drawn["outcome_prices"] = settle(drawn["outcome_prices"], drawn["closed"])
    clean = drawn[drawn["outcome_prices"].isin(["[1, 0]", "[0, 1]"]) & (drawn["closed"] == 1)]
    logger.info("%s: %d markets drawn, %d with a clean payoff", a.split, len(drawn), len(clean))
    trades = download(clean, start, end)
    keep = select(clean, trades, sampler_args(["--n-markets", str(n_markets)]))
    trades = trades[trades["market_id"].isin(keep)]
    trades = trades.assign(taker=pd.factorize(trades["taker"])[0])
    assert trades["price"].between(0.0, 1.0).all(), "price outside [0, 1]"
    assert (trades["taker"] >= 0).all(), "trade without a wallet"
    a.out.mkdir(parents=True, exist_ok=True)
    clean[clean["market_id"].isin(keep)].to_parquet(a.out / "markets.parquet", index=False)
    trades.to_parquet(a.out / "quant_sample.parquet", index=False)
    logger.info("wrote %d markets, %d trades", len(keep), len(trades))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
