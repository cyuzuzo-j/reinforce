"""Sample match questions, with the Combos (parlays) that have a leg in them.

Markets are drawn from listing facts only, then filtered on activity in their first 32 hours.
Combo activity never decides what is kept. Trades are cached by row group, so a run can resume.

    PYTHONPATH=. python scripts/build_combo_sample_20270102.py --report sample.json
"""
from __future__ import annotations

import argparse
import json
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
from build_sample import COLUMNS, REPO_ID, _overlapping_row_groups
from huggingface_hub import HfFileSystem, hf_hub_download

logger = logging.getLogger("build_combo_sample")
RELEASE = "2026-12-24"
SPLITS = {"dev0102": ("2026-07-01", "2026-11-01", 1500),
          "test0102": ("2026-11-01", "2026-12-23", 800)}
PER_MATCH, MIN_EARLY_TRADES, MIN_BARS, TRIES = 3, 20, 33, 8
SCORED = Path("docs/daily_plans/results_20270102/scored_before.txt")
# In these leagues ``end_date`` is after the match, not its start: in over half of the dev markets
# the last price before it was within 5 cents of 0 or 1. WTA is added as the same sport as ATP.
LATE_END = ("lol", "cs2", "val", "dota2", "codmw", "mlbb", "ow", "hok", "r6siege", "ufc", "atp",
            "wta", "ptc")
MATCHES = r"\bvs\.?\b|win on 20\d\d|spread:|\bo/u\b"


def draw_markets(path: str) -> pd.DataFrame:
    """Random match questions per split, from listing facts. ``match`` joins sibling events."""
    sql = r"""
        SELECT CAST(id AS VARCHAR) AS market_id, event_id, event_slug, question, created_at, end_date,
               closed, outcome_prices, regexp_extract(event_slug, '^(.*?\d{4}-\d{2}-\d{2})', 1) AS match
        FROM read_parquet($1)
        WHERE created_at >= CAST($2 AS TIMESTAMPTZ) AND end_date < CAST($3 AS TIMESTAMPTZ)
          AND regexp_matches(lower(concat_ws(' ', question, event_title)), $4)
        ORDER BY id"""
    con = duckdb.connect()
    con.execute("SET timezone = 'UTC'")
    df = con.execute(sql, [path, "2026-07-01", "2026-12-23", MATCHES]).fetch_df()
    con.close()
    df = df[(df["match"] != "") & ~df["match"].str.split("-").str[0].isin(LATE_END)]
    for col in ("created_at", "end_date"):
        df[col] = pd.to_datetime(df[col], utc=True).astype("datetime64[us, UTC]")
    day = pd.to_datetime(df["match"].str[-10:], utc=True, errors="coerce")
    life = (df["end_date"] - df["created_at"]).dt.total_seconds() / 86_400
    wait = (df["end_date"] - day).dt.total_seconds() / 86_400
    scored = df.loc[df["market_id"].isin(SCORED.read_text().split()), "match"]
    df = df[life.between(2, 30) & wait.between(0, 2) & ~df["match"].isin(scored)]
    parts = []
    for name, (start, end, _) in SPLITS.items():
        inside = ((df["created_at"] >= pd.Timestamp(start, tz="UTC"))
                  & (df["end_date"] < pd.Timestamp(end, tz="UTC")))
        parts.append(df[inside].assign(split=name))
    out = pd.concat(parts).sample(frac=1, random_state=1)
    # A match can list markets in both periods. It then belongs to dev only.
    dev = out.loc[out["split"] == "dev0102", "match"]
    return out[(out["split"] == "dev0102") | ~out["match"].isin(dev)]


def retry(call):
    """Run ``call`` again after a pause when the host refuses or drops a request."""
    for attempt in range(TRIES):
        try:
            return call()
        except (OSError, RuntimeError) as e:  # HTTP errors of the hub are OSErrors
            if attempt == TRIES - 1:
                raise
            logger.info("read failed (%s), waiting", type(e).__name__)
            time.sleep(20 * (attempt + 1))
    raise AssertionError("unreachable")


def download(markets: pd.DataFrame, raw: Path) -> None:
    """Cache the trades of ``markets`` and the time of every block seen, one file per row group."""
    if (raw / "complete").exists():
        return
    path = f"datasets/{REPO_ID}@v{RELEASE}/{RELEASE}/quant.parquet"
    wanted, local = pa.array(markets["market_id"], pa.string()), threading.local()
    fs = retry(HfFileSystem)
    meta = retry(lambda: pq.ParquetFile(fs.open(path)).metadata)

    def read(i: int) -> None:
        target = raw / f"trades_{i}.parquet"
        if target.exists():
            return

        def table() -> pa.Table:
            local.file = pq.ParquetFile(fs.open(path, block_size=1 << 20), metadata=meta,
                                        pre_buffer=True)
            return local.file.read_row_group(i, columns=COLUMNS)

        t = retry(table)
        blocks = t.select(["block_number", "timestamp"]).group_by("block_number").aggregate(
            [("timestamp", "min")])
        pq.write_table(blocks, raw / f"blocks_{i}.parquet")
        keep = pc.is_in(t["market_id"].cast(pa.string()), value_set=wanted)
        pq.write_table(t.filter(keep), target.with_suffix(".part"))
        target.with_suffix(".part").rename(target)

    span = (pd.Timestamp(x, tz="UTC").timestamp() for x in ("2026-07-01", RELEASE))
    groups = _overlapping_row_groups(meta, *span)
    logger.info("reading %d of %d row groups", len(groups), meta.num_row_groups)
    with ThreadPoolExecutor(6) as pool:
        for n, _ in enumerate(pool.map(read, groups)):
            if n % 50 == 0:
                logger.info("%d row groups done", n)
    (raw / "complete").touch()


def activity(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Early trades and bar count of each drawn market, up to the scheduled end."""
    return con.execute("""
        WITH f AS (SELECT market_id, min(datetime) AS first FROM t WHERE NOT late GROUP BY 1)
        SELECT market_id, count(*) FILTER (datetime < first + INTERVAL 32 HOUR) AS early_trades,
               date_diff('hour', date_trunc('hour', min(datetime)),
                         date_trunc('hour', max(datetime))) + 1 AS n_bars
        FROM t JOIN f USING (market_id) WHERE NOT late GROUP BY 1""").fetch_df()


def settle(df: pd.DataFrame) -> pd.Series:
    """Payoff of closed markets whose final quote is within 1 cent of 0 or 1, else NaN."""
    yes = df["outcome_prices"].str.extract(r"([0-9.]+)", expand=False).astype(float)
    return yes.round().where(df["closed"].astype(bool) & ((yes >= 0.99) | (yes <= 0.01)))


def write_split(name: str, drawn: pd.DataFrame, con: duckdb.DuckDBPyConnection, out: Path) -> dict:
    """Write markets, trades and Combo legs of one split. Returns counts for the report."""
    df = drawn[drawn["split"] == name].merge(activity(con), on="market_id", how="left")
    active = df[df["early_trades"] >= MIN_EARLY_TRADES]
    long_enough = active[active["n_bars"] >= MIN_BARS]
    ready = long_enough.assign(payoff=settle(long_enough)).dropna(subset="payoff")
    keep = ready[ready.groupby("match").cumcount() < PER_MATCH].head(SPLITS[name][2])
    keep = keep.assign(outcome_prices=keep["payoff"].map({1.0: "[1, 0]", 0.0: "[0, 1]"}))
    con.register("keep", keep[["market_id"]])
    trades = con.execute("""
        SELECT market_id, datetime, price, usd_amount, token_amount, side FROM t
        SEMI JOIN keep USING (market_id)
        ORDER BY market_id, block_number, log_index""").fetch_df()
    legs = con.execute("""SELECT market_id, datetime, needs_yes FROM legs
                          SEMI JOIN keep USING (market_id) ORDER BY market_id, datetime""").fetch_df()
    assert trades["price"].between(0, 1).all(), "price outside [0, 1]"
    (out / name).mkdir(parents=True, exist_ok=True)
    keep.to_parquet(out / name / "markets.parquet", index=False)
    trades.to_parquet(out / name / "quant_sample.parquet", index=False, row_group_size=50_000)
    legs.to_parquet(out / name / "combo_legs.parquet", index=False)
    return {"candidates": len(df), "active_early": len(active), "long_enough": len(long_enough),
            "clean_payoff": len(ready), "kept": len(keep), "matches": int(keep["match"].nunique()),
            "trades": len(trades), "combo_legs": len(legs),
            "markets_with_a_combo": int(legs["market_id"].nunique())}


def open_tables(raw: Path, markets: pd.DataFrame, combos: str) -> duckdb.DuckDBPyConnection:
    """Tables ``t`` (trades, flagged when after the scheduled end) and ``legs`` (timed Combos)."""
    con = duckdb.connect()
    con.execute("SET timezone = 'UTC'")
    con.register("m", markets[["market_id", "end_date"]])
    # After the scheduled end only the last trade is needed, to know when a market really finished.
    con.execute("""
        CREATE TABLE t AS
        WITH q AS (SELECT m.market_id, to_timestamp(q.timestamp) AS datetime, price, usd_amount,
                          token_amount, side, block_number, log_index,
                          to_timestamp(q.timestamp) > end_date AS late
                   FROM read_parquet($1) q JOIN m ON CAST(q.market_id AS VARCHAR) = m.market_id),
        last AS (SELECT unnest(arg_max(q, block_number::HUGEINT * 1000000 + log_index))
                 FROM q WHERE late GROUP BY market_id)
        SELECT * FROM q WHERE NOT late UNION ALL SELECT * FROM last""", [f"{raw}/trades_*.parquet"])
    # A Combo gets the time of the first known block at or after its own: never early.
    con.execute("""
        CREATE TABLE legs AS
        WITH b AS (SELECT DISTINCT block_number, timestamp_min AS ts FROM read_parquet($1)),
        l AS (SELECT first_block, unnest(leg_market_id) AS market_id,
                     unnest(leg_outcome) = 'token1' AS needs_yes FROM read_parquet($2))
        SELECT l.market_id, to_timestamp(b.ts) AS datetime, needs_yes, b.block_number - first_block AS lag
        FROM (SELECT l.* FROM l SEMI JOIN m USING (market_id)) l
        ASOF JOIN b ON l.first_block <= b.block_number""", [f"{raw}/blocks_*.parquet", combos])
    return con


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--raw", type=Path, default=Path("data/raw0102"))
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub"):  # these log signed URLs
        logging.getLogger(noisy).setLevel(logging.WARNING)
    a.raw.mkdir(parents=True, exist_ok=True)
    files = {name: retry(lambda n=name, tag=tag: hf_hub_download(
        REPO_ID, f"{RELEASE}/{n}.parquet", repo_type="dataset", revision=tag))
        for name, tag in (("markets", f"v{RELEASE}"), ("combos", f"v{RELEASE}.1"))}
    drawn = draw_markets(files["markets"])
    logger.info("%s", drawn.groupby("split")["match"].agg(["size", "nunique"]).to_dict("index"))
    download(drawn, a.raw)
    con = open_tables(a.raw, drawn, files["combos"])
    report = {s: write_split(s, drawn, con, a.out) for s in SPLITS}
    lag = con.execute("SELECT quantile_disc(lag, [0.5, 0.99, 1.0]) FROM legs").fetchone()[0]
    report["combo_block_to_known_block_lag_q50_q99_max"] = [int(v) for v in lag]
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
