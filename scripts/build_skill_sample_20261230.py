"""Sample random markets, one per event, and label each taker by its earlier record.

One pass over the trades of April to December 2026 yields the trades of all candidate markets
and, for every month, what each taker did in each market. ``wallet_skill`` turns the latter
into scores that end before a market's creation month. Row groups are cached under --raw, so an
interrupted run resumes.

    PYTHONPATH=. python scripts/build_skill_sample_20261230.py --out data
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
from build_sample import REPO_ID, _overlapping_row_groups
from huggingface_hub import HfFileSystem, hf_hub_download

from polymarket_gym.wallet_skill import (
    MIN_EVENTS,
    MIN_T,
    classify,
    monthly_tables,
    wallet_scores,
)

logger = logging.getLogger("build_skill_sample")
RELEASE = "2026-12-24"
SPLITS = {"dev30": ("2026-06-01", "2026-10-01", 1500), "test30": ("2026-10-01", "2026-12-22", 800)}
MONTHS = {"dev30": ["2026-06", "2026-07", "2026-08", "2026-09"],
          "test30": ["2026-10", "2026-11", "2026-12"]}
SPAN = ("2026-04-01", "2026-12-24")
SCORED = Path("docs/daily_plans/results_20261230/scored_before.txt")
READ = ["timestamp", "block_number", "log_index", "market_id", "price", "usd_amount",
        "token_amount", "side", "taker"]
KEEP = ["market_id", "datetime", "price", "usd_amount", "token_amount", "side", "taker_class"]


def settle(raw: pd.Series, closed: pd.Series) -> pd.Series:
    """Snap final quotes of closed markets to a 0/1 payoff if within 1 cent of it.

    From the 2026-12-28 run: for many markets the snapshot stores the last quote.
    """
    yes = raw.str.extract(r"([0-9.]+)", expand=False).astype(float)
    done = closed.astype(bool)
    return raw.mask(done & (yes >= 0.99), "[1, 0]").mask(done & (yes <= 0.01), "[0, 1]")


def draw_markets(path: str, start: str, end: str) -> pd.DataFrame:
    """One random market per unscored event, using only facts known at listing."""
    sql = """
        WITH seen AS (SELECT DISTINCT event_id FROM read_parquet($1)
                      WHERE CAST(id AS VARCHAR) IN (SELECT unnest($2)))
        SELECT m.* EXCLUDE (id), CAST(id AS VARCHAR) AS market_id
        FROM read_parquet($1) m ANTI JOIN seen USING (event_id)
        WHERE created_at >= CAST($3 AS TIMESTAMPTZ) AND end_date < CAST($4 AS TIMESTAMPTZ)
          AND date_diff('day', created_at, end_date) BETWEEN 2 AND 120 AND event_id IS NOT NULL
        ORDER BY id"""
    con = duckdb.connect()
    con.execute("SET timezone = 'UTC'")
    df = con.execute(sql, [path, SCORED.read_text().split(), start, end]).fetch_df()
    con.close()
    for col in ("end_date", "created_at"):
        df[col] = pd.to_datetime(df[col], utc=True)
    df = df.sample(frac=1.0, random_state=30).drop_duplicates("event_id")
    df["outcome_prices"] = settle(df["outcome_prices"], df["closed"])
    return df[df["outcome_prices"].isin(["[1, 0]", "[0, 1]"]) & (df["closed"] == 1)]


def rated_markets(path: str) -> pd.DataFrame:
    """Markets whose trades count towards a record: scheduled life of at least 2 days."""
    con = duckdb.connect()
    df = con.execute("""SELECT CAST(id AS VARCHAR) AS market_id, CAST(event_id AS VARCHAR)
        AS event_id FROM read_parquet(?) WHERE event_id IS NOT NULL
        AND date_diff('day', created_at, end_date) >= 2""", [path]).fetch_df()
    con.close()
    return df


def scan(sample_ids: list[str], rated_ids: list[str], raw: Path) -> None:
    """Write sample trades, monthly flows and last prices of every row group to ``raw``."""
    if (raw / "complete").exists():
        return
    path = f"datasets/{REPO_ID}@v{RELEASE}/{RELEASE}/quant.parquet"
    wanted, rated = pa.array(sample_ids, pa.string()), pa.array(rated_ids, pa.string())
    local = threading.local()

    def read(i: int) -> None:
        if (raw / f"last_{i}.parquet").exists():  # written last, so the group is complete
            return
        if not hasattr(local, "file"):
            local.file = pq.ParquetFile(HfFileSystem().open(path, block_size=1 << 20),
                                        pre_buffer=True)
            local.con = duckdb.connect()
            local.con.execute("SET threads = 1")
        t = local.file.read_row_group(i, columns=READ)
        t = t.set_column(READ.index("market_id"), "market_id", t["market_id"].cast(pa.string()))
        own = t.filter(pc.is_in(t["market_id"], value_set=wanted))
        own = local.con.execute("SELECT * EXCLUDE (taker), hash(taker) AS wallet FROM own")
        pq.write_table(own.to_arrow_table(), raw / f"trades_{i}.parquet")
        flows, last = monthly_tables(
            local.con, t.filter(pc.is_in(t["market_id"], value_set=rated)))
        pq.write_table(flows, raw / f"flows_{i}.parquet")
        pq.write_table(last, raw / f"last_{i}.parquet")

    with HfFileSystem().open(path) as handle:
        meta = pq.ParquetFile(handle).metadata
    groups = _overlapping_row_groups(
        meta, *(pd.Timestamp(x, tz="UTC").timestamp() for x in SPAN))
    logger.info("reading %d of %d row groups", len(groups), meta.num_row_groups)
    with ThreadPoolExecutor(6) as pool:
        for n, _ in enumerate(pool.map(read, groups)):
            if n % 100 == 0:
                logger.info("%d row groups done", n)
    assert len(list(raw.glob("last_*.parquet"))) == len(groups), "row groups missing"
    (raw / "complete").touch()


def score_months(raw: Path, rated: pd.DataFrame, months: list[str]) -> tuple[pd.DataFrame, dict]:
    """Taker classes for markets created in each of ``months``, and how many there are."""
    con = duckdb.connect()
    con.register("rated", rated)
    con.execute(f"""CREATE TABLE f AS SELECT month, market_id, event_id, wallet,
        sum(net) AS net, sum(cost) AS cost, sum(gross) AS gross
        FROM read_parquet('{raw}/flows_*.parquet') JOIN rated USING (market_id) GROUP BY ALL""")
    con.execute(f"CREATE TABLE l AS SELECT * FROM read_parquet('{raw}/last_*.parquet')")
    labels, counts = [], {}
    for month in months:
        scores = wallet_scores(con, con.table("f"), con.table("l"), pd.Timestamp(month))
        kind = classify(scores)
        rated_t = scores.loc[scores["n_events"] >= MIN_EVENTS, "t"]
        counts[month] = {"wallets_rated": len(kind), "skilled": int((kind == 2).sum()),
                         "share_t_at_or_above_2": round(float((rated_t >= MIN_T).mean()), 4),
                         "share_t_at_or_below_-2": round(float((rated_t <= -MIN_T).mean()), 4)}
        scores.assign(month=month).to_parquet(raw / f"scores_{month}.parquet", index=False)
        labels.append(kind.rename("taker_class").reset_index().assign(month=month))
        logger.info("%s: %s", month, counts[month])
    con.close()
    return pd.concat(labels), counts


def select_fast(markets: pd.DataFrame, trades: pd.DataFrame, n_markets: int) -> list[str]:
    """``build_sample.select`` with its default limits, without building every bar.

    Bars run without gaps from the first trade to the last one before the scheduled end, so
    their number follows from two timestamps.
    """
    ends = markets.set_index("market_id")["end_date"]
    first = trades.groupby("market_id")["datetime"].min()
    early = trades["datetime"] < trades["market_id"].map(first) + pd.Timedelta("32h")
    counts = trades.loc[early].groupby("market_id").size()
    inside = trades[trades["datetime"] <= trades["market_id"].map(ends)]
    last = inside.groupby("market_id")["datetime"].max()
    bars = (last.dt.floor("1h") - first[last.index].dt.floor("1h")) // pd.Timedelta("1h") + 1
    active = set(counts.index[counts >= 50])
    long_enough = set(bars.index[bars >= 33])
    ordered = [m for m in markets["market_id"] if m in active]  # still in random order
    keep = [m for m in ordered if m in long_enough]
    logger.info("%d candidates, %d active early, %d dropped for < 33 bars", len(markets),
                len(ordered), len(ordered) - len(keep))
    return keep[:n_markets]


def write_split(name: str, markets: pd.DataFrame, trades: pd.DataFrame, labels: pd.DataFrame,
                out: Path) -> dict:
    """Keep trades up to the scheduled end, plus the last one after it (for purging)."""
    ends = markets.set_index("market_id")["end_date"]
    own = trades[trades["market_id"].isin(ends.index)]
    late = own["datetime"] > own["market_id"].map(ends)
    own = pd.concat([own[~late], own[late].groupby("market_id").tail(1)])
    own = own.sort_values(["market_id", "block_number", "log_index"], kind="stable")
    keep = select_fast(markets, own, SPLITS[name][2])
    own = own[own["market_id"].isin(keep)]
    created = markets.set_index("market_id")["created_at"].dt.strftime("%Y-%m")
    own = own.assign(month=own["market_id"].map(created))
    first = own.groupby("market_id")["datetime"].min()
    assert (first.dt.strftime("%Y-%m") >= created[first.index]).all(), "traded before creation"
    own = own.merge(labels, on=["month", "wallet"], how="left", validate="many_to_one")
    own["taker_class"] = own["taker_class"].fillna(0).astype("int8")  # 0: too little record
    assert own["price"].between(0.0, 1.0).all(), "price outside [0, 1]"
    (out / name).mkdir(parents=True, exist_ok=True)
    markets[markets["market_id"].isin(keep)].to_parquet(out / name / "markets.parquet",
                                                        index=False)
    own[KEEP].to_parquet(out / name / "quant_sample.parquet", index=False)
    share = own.groupby("taker_class")["token_amount"].sum() / own["token_amount"].sum()
    logger.info("%s: %d markets, %d trades", name, len(keep), len(own))
    return {"candidates": len(markets), "markets": len(keep), "trades": len(own),
            "volume_share_by_taker_class": share.round(4).to_dict()}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--raw", type=Path, default=Path("data/raw30"))
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub"):  # these log signed URLs
        logging.getLogger(noisy).setLevel(logging.WARNING)
    a.raw.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(REPO_ID, f"{RELEASE}/markets.parquet", repo_type="dataset",
                           revision=f"v{RELEASE}")
    drawn = {s: draw_markets(path, start, end) for s, (start, end, _) in SPLITS.items()}
    rated = rated_markets(path)
    ids = pd.concat(drawn.values())["market_id"].tolist()
    logger.info("%d candidate markets, %d rated markets", len(ids), len(rated))
    scan(ids, rated["market_id"].tolist(), a.raw)
    trades = pd.concat([pd.read_parquet(f) for f in sorted(a.raw.glob("trades_*.parquet"))])
    trades["datetime"] = pd.to_datetime(trades["timestamp"].astype("int64"), unit="s", utc=True)
    trades = trades.sort_values(["market_id", "block_number", "log_index"], kind="stable")
    report = {}
    for split, markets in drawn.items():
        labels, counts = score_months(a.raw, rated, MONTHS[split])
        report[split] = write_split(split, markets, trades, labels, a.out) | {"records": counts}
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
