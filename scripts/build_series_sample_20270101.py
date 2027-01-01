"""Sample recurring questions, with the pricing bias of the earlier events of each series.

Markets are drawn from listing facts only, then filtered on activity in their first 32 hours.
Writes one pool of markets per split (for the gate) and a smaller A/B sample in the format
of ``MarketLoader``. Trades are read month by month and cached, so a run can resume.

    PYTHONPATH=. python scripts/build_series_sample_20270101.py --report sample.json
"""
from __future__ import annotations

import argparse
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from build_sample import COLUMNS, REPO_ID, _overlapping_row_groups
from huggingface_hub import HfFileSystem, hf_hub_download

from polymarket_gym.series_bias import (
    LISTING,
    MIN_EARLY_TRADES,
    series_bias,
    series_key,
)

logger = logging.getLogger("build_series_sample")
RELEASE = "2026-12-24"
FIRST_TRADE = "2026-01-15"  # earlier events must be seen from their first trade
SPLITS = {"dev0101": ("2026-05-01", "2026-10-01", 1500),
          "test0101": ("2026-10-01", "2026-12-22", 800)}
POOL_PER_EVENT, PER_EVENT, PER_SERIES, MIN_PRIOR_EVENTS, MIN_BARS = 10, 3, 40, 3, 33
SCORED = Path("docs/daily_plans/results_20270101/scored_before.txt")
EXCLUDED = (r"temperature|up or down|\bvs\.?\b|\bo/u\b|spread:|win on 20\d\d|exact score|"
            r"both teams|handicap")


def settle(raw: pd.Series, closed: pd.Series) -> pd.Series:
    """Payoff of closed markets whose final quote is within 1 cent of 0 or 1, else NaN."""
    yes = raw.str.extract(r"([0-9.]+)", expand=False).astype(float)
    done = closed.astype(bool)
    return yes.round().where(done & ((yes >= 0.99) | (yes <= 0.01)))


def load_markets(path: str) -> pd.DataFrame:
    """All markets since ``FIRST_TRADE`` that are not weather, "up or down" or matches."""
    sql = """
        SELECT CAST(id AS VARCHAR) AS market_id, event_id, question, created_at, end_date, closed,
               outcome_prices, coalesce(event_title, question) AS title
        FROM read_parquet($1)
        WHERE created_at >= CAST($2 AS TIMESTAMPTZ) AND event_id IS NOT NULL
          AND end_date IS NOT NULL AND coalesce(event_title, question) IS NOT NULL
          AND NOT regexp_matches(lower(concat_ws(' ', question, event_title)), $3)
        ORDER BY id"""
    con = duckdb.connect()
    con.execute("SET timezone = 'UTC'")
    df = con.execute(sql, [path, FIRST_TRADE, EXCLUDED]).fetch_df()
    con.close()
    for col in ("end_date", "created_at"):
        df[col] = pd.to_datetime(df[col], utc=True).astype("datetime64[us, UTC]")
    df["series"] = series_key(df.pop("title"))
    return df


def draw(markets: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Random markets of unscored events with enough earlier events, from listing facts."""
    scored = markets["market_id"].isin(SCORED.read_text().split())
    life = (markets["end_date"] - markets["created_at"]).dt.total_seconds() / 86_400
    ok = ((markets["created_at"] >= pd.Timestamp(start, tz="UTC"))
          & (markets["end_date"] < pd.Timestamp(end, tz="UTC")) & life.between(2, 120)
          & ~markets["event_id"].isin(markets.loc[scored, "event_id"]))
    df = markets[ok]
    events = markets.groupby(["series", "event_id"], as_index=False)["end_date"].min()
    pairs = df[["series", "event_id", "created_at"]].drop_duplicates(["series", "event_id"])
    pairs = pairs.merge(events, on="series", suffixes=("", "_prior"))
    earlier = pairs[pairs["end_date"] < pairs["created_at"]].groupby("event_id").size()
    df = df[df["event_id"].map(earlier).fillna(0) >= MIN_PRIOR_EVENTS].sample(frac=1, random_state=1)
    return df[df.groupby("event_id").cumcount() < POOL_PER_EVENT]


def download(ids: list[str], raw: Path) -> None:
    """Cache the trades of ``ids``, one file per row group. A complete cache needs no network."""
    if (raw / "complete").exists():
        return
    path = f"datasets/{REPO_ID}@v{RELEASE}/{RELEASE}/quant.parquet"
    wanted, local = pa.array(ids, pa.string()), threading.local()

    def read(i: int) -> None:
        target = raw / f"trades_{i}.parquet"
        if target.exists():
            return
        if not hasattr(local, "file"):
            local.file = pq.ParquetFile(HfFileSystem().open(path, block_size=1 << 20),
                                        metadata=meta, pre_buffer=True)
        t = local.file.read_row_group(i, columns=COLUMNS)
        pq.write_table(t.filter(pc.is_in(t["market_id"].cast(pa.string()), value_set=wanted)),
                       target.with_suffix(".part"))
        target.with_suffix(".part").rename(target)

    with HfFileSystem().open(path) as handle:
        meta = pq.ParquetFile(handle).metadata
    span = (pd.Timestamp(x, tz="UTC").timestamp() for x in (FIRST_TRADE, RELEASE))
    groups = _overlapping_row_groups(meta, *span)
    logger.info("reading %d of %d row groups", len(groups), meta.num_row_groups)
    with ThreadPoolExecutor(4) as pool:
        for n, _ in enumerate(pool.map(read, groups)):
            if n % 100 == 0:
                logger.info("%d row groups done", n)
    (raw / "complete").touch()


def hourly_bars(raw: Path, ends: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per market and traded hour, over all cached trades.

    With ``ends`` (market_id, end_date), only those markets and only up to the scheduled end,
    like ``build_bars``. An hour can hold trades from both sides of the end.
    """
    con = duckdb.connect()
    con.execute("SET timezone = 'UTC'")
    cut = ""
    if ends is not None:
        con.register("ends", ends[["market_id", "end_date"]])
        cut = """JOIN ends e ON CAST(q.market_id AS VARCHAR) = e.market_id
                 WHERE to_timestamp(q.timestamp) <= e.end_date"""
    df = con.execute(f"""
        WITH t AS (SELECT q.*, block_number::HUGEINT * 1000000 + log_index AS pos
                   FROM read_parquet($1) q {cut})
        SELECT CAST(market_id AS VARCHAR) AS market_id, timestamp // 3600 AS h,
               arg_min(price, pos) AS open, arg_max(price, pos) AS close, count(*) AS n_trades,
               sum(abs(usd_amount)) AS usd, sum(abs(token_amount)) AS tokens,
               sum(CASE side WHEN 'BUY' THEN 1 ELSE -1 END * abs(token_amount)) AS net_tokens
        FROM t GROUP BY 1, 2 ORDER BY 1, 2""", [f"{raw}/trades_*.parquet"]).fetch_df()
    con.close()
    df["hour"] = pd.to_datetime(df.pop("h").astype("int64") * 3600, unit="s", utc=True)
    df["hour"] = df["hour"].astype("datetime64[us, UTC]")
    assert df["close"].between(0, 1).all(), "price outside [0, 1]"
    return df


def decision_rows(pool: pd.DataFrame, hourly: pd.DataFrame) -> pd.DataFrame:
    """Each market at its first possible entry: the first traded bar after the 32nd.

    ``hourly`` must stop at the scheduled end of each market.
    """
    h = hourly.assign(first=hourly.groupby("market_id")["hour"].transform("min"))
    start = h["first"] + LISTING
    early = h[h["hour"] < start].groupby("market_id").agg(
        first=("first", "first"), early_trades=("n_trades", "sum"), p0=("close", "first"),
        p=("close", "last"), net=("net_tokens", "sum"), tokens=("tokens", "sum"))
    late = h[h["hour"] >= start]
    entry = late.groupby("market_id").first()[["hour", "open", "usd"]]
    entry.columns = ["entry_hour", "entry", "entry_usd"]
    after = late[late["hour"] <= late["market_id"].map(entry["entry_hour"]) + pd.Timedelta("23h")]
    entry["last24"] = after.groupby("market_id")["close"].last()
    entry["last_hour"] = late.groupby("market_id")["hour"].max()
    return pool.join(early, on="market_id", how="left").join(entry, on="market_id", how="left")


def ab_sample(pool: pd.DataFrame, n: int) -> pd.DataFrame:
    """At most 3 markets per event and 40 per series, in the random order of the draw."""
    df = pool[pool.groupby("event_id").cumcount() < PER_EVENT]
    return df[df.groupby("series").cumcount() < PER_SERIES].head(n)


def write_ab(markets: pd.DataFrame, raw: Path, out: Path) -> int:
    """Trades up to the scheduled end, plus the last one after it (for purging)."""
    con = duckdb.connect()
    con.execute("SET timezone = 'UTC'")
    con.register("m", markets[["market_id", "end_date"]])
    con.execute("""
        CREATE TABLE t AS
        SELECT m.market_id, to_timestamp(q.timestamp) AS datetime, price, usd_amount,
               token_amount, side, block_number, log_index, to_timestamp(q.timestamp) > end_date AS late,
               row_number() OVER (PARTITION BY m.market_id, late
                                  ORDER BY block_number DESC, log_index DESC) AS back
        FROM read_parquet($1) q JOIN m ON CAST(q.market_id AS VARCHAR) = m.market_id""",
                [f"{raw}/trades_*.parquet"])
    df = con.execute("""SELECT market_id, datetime, price, usd_amount, token_amount, side FROM t
                        WHERE NOT late OR back = 1
                        ORDER BY market_id, block_number, log_index""").fetch_df()
    con.close()
    out.mkdir(parents=True, exist_ok=True)
    table = markets.assign(outcome_prices=markets["payoff"].map({1.0: "[1, 0]", 0.0: "[0, 1]"}))
    table.to_parquet(out / "markets.parquet", index=False)
    df.to_parquet(out / "quant_sample.parquet", index=False, row_group_size=50_000)
    return len(df)


def write_split(name: str, drawn: pd.DataFrame, markets: pd.DataFrame, hourly: pd.DataFrame,
                a: argparse.Namespace) -> dict:
    """Write the pool and the A/B sample of one split. Returns counts for the report."""
    df = decision_rows(drawn, hourly_bars(a.raw, drawn))
    active = df["early_trades"] >= MIN_EARLY_TRADES
    n_bars = (df["last_hour"] - df["first"]) / pd.Timedelta("1h") + 1
    df["payoff"] = settle(df["outcome_prices"], df["closed"])
    long_enough = active & (n_bars >= MIN_BARS)
    pool = df[long_enough & df["payoff"].notna()]
    pool = pool.join(series_bias(pool, markets, hourly))
    ab = ab_sample(pool, SPLITS[name][2])
    n_trades = write_ab(ab, a.raw, a.out / name)
    pool.to_parquet(a.out / name / "pool.parquet", index=False)
    return {"candidates": len(df), "active_early": int(active.sum()),
            "long_enough": int(long_enough.sum()), "pool": len(pool),
            "pool_events": int(pool["event_id"].nunique()),
            "pool_series": int(pool["series"].nunique()),
            "pool_without_history": int((pool["n_prior_events"] == 0).sum()),
            "ab_markets": len(ab), "ab_events": int(ab["event_id"].nunique()),
            "ab_series": int(ab["series"].nunique()), "ab_trades": n_trades,
            "pool_top_series": pool["series"].value_counts().head(12).to_dict()}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--raw", type=Path, default=Path("data/raw0101"))
    p.add_argument("--markets", type=Path, help="local copy of the release's markets.parquet")
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub"):  # these log signed URLs
        logging.getLogger(noisy).setLevel(logging.WARNING)
    a.raw.mkdir(parents=True, exist_ok=True)
    markets = load_markets(str(a.markets or hf_hub_download(
        REPO_ID, f"{RELEASE}/markets.parquet", repo_type="dataset", revision=f"v{RELEASE}")))
    drawn = {s: draw(markets, start, end) for s, (start, end, _) in SPLITS.items()}
    # An event can list markets in both periods. It then belongs to dev only.
    dev, test = drawn.values()
    drawn["test0101"] = test[~test["event_id"].isin(dev["event_id"])]
    series = set(pd.concat(drawn.values())["series"])
    need = markets[markets["series"].isin(series)]
    logger.info("%d markets in %d series", len(need), len(series))
    download(need["market_id"].tolist(), a.raw)
    hourly = hourly_bars(a.raw)
    logger.info("%d market-hours", len(hourly))
    report = {s: write_split(s, m, need, hourly, a) for s, m in drawn.items()}
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
