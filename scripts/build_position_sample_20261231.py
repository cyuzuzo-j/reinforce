"""Sample markets of mixed topics and keep the side and both wallets of every trade.

Markets are drawn before trades are read, at most three per event. Weather, "up or down" and
match questions are left out by their text, because they would crowd out everything else.
Wallets become integer codes per market. Row groups are cached, so an interrupted run resumes.

    PYTHONPATH=. python scripts/build_position_sample_20261231.py --report sample.json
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

logger = logging.getLogger("build_position_sample")
RELEASE = "2026-12-24"
SPLITS = {"dev31": ("2026-05-01", "2026-10-01", 1500), "test31": ("2026-10-01", "2026-12-22", 800)}
PER_EVENT, MIN_EARLY_TRADES, MIN_BARS = 3, 20, 33
SCORED = Path("docs/daily_plans/results_20261231/scored_before.txt")
READ = ["timestamp", "block_number", "log_index", "market_id", "price", "usd_amount",
        "token_amount", "side", "maker", "taker"]
KEEP = ["market_id", "datetime", "price", "usd_amount", "token_amount", "side", "maker_id",
        "taker_id"]
EXCLUDED = (r"temperature|up or down|\bvs\.?\b|\bo/u\b|spread:|win on 20\d\d|exact score|"
            r"both teams|handicap")


def settle(raw: pd.Series, closed: pd.Series) -> pd.Series:
    """Snap final quotes of closed markets to a 0/1 payoff if within 1 cent (2026-12-28 run)."""
    yes = raw.str.extract(r"([0-9.]+)", expand=False).astype(float)
    done = closed.astype(bool)
    return raw.mask(done & (yes >= 0.99), "[1, 0]").mask(done & (yes <= 0.01), "[0, 1]")


def draw_markets(path: str, start: str, end: str) -> pd.DataFrame:
    """Random markets of unscored events, using only facts known at listing."""
    sql = """
        WITH seen AS (SELECT DISTINCT event_id FROM read_parquet($1)
                      WHERE CAST(id AS VARCHAR) IN (SELECT unnest($2)))
        SELECT m.* EXCLUDE (id), CAST(id AS VARCHAR) AS market_id
        FROM read_parquet($1) m ANTI JOIN seen USING (event_id)
        WHERE created_at >= CAST($3 AS TIMESTAMPTZ) AND end_date < CAST($4 AS TIMESTAMPTZ)
          AND date_diff('day', created_at, end_date) BETWEEN 2 AND 120 AND event_id IS NOT NULL
          AND NOT regexp_matches(lower(concat_ws(' ', question, event_title)), $5)
        ORDER BY id"""
    con = duckdb.connect()
    con.execute("SET timezone = 'UTC'")
    df = con.execute(sql, [path, SCORED.read_text().split(), start, end, EXCLUDED]).fetch_df()
    con.close()
    for col in ("end_date", "created_at"):
        df[col] = pd.to_datetime(df[col], utc=True)
    df = df.sample(frac=1.0, random_state=31)
    df = df[df.groupby("event_id").cumcount() < PER_EVENT]
    df["outcome_prices"] = settle(df["outcome_prices"], df["closed"])
    return df[df["outcome_prices"].isin(["[1, 0]", "[0, 1]"]) & (df["closed"] == 1)]


def download(ids: list[str], raw: Path) -> pd.DataFrame:
    """Trades of ``ids`` over the span of both splits, in chain order."""
    path = f"datasets/{REPO_ID}@v{RELEASE}/{RELEASE}/quant.parquet"
    wanted, local = pa.array(ids, pa.string()), threading.local()

    def read(i: int) -> None:
        target = raw / f"trades_{i}.parquet"
        if target.exists():
            return
        if not hasattr(local, "file"):
            local.file = pq.ParquetFile(HfFileSystem().open(path, block_size=1 << 20),
                                        pre_buffer=True)
        t = local.file.read_row_group(i, columns=READ)
        pq.write_table(t.filter(pc.is_in(t["market_id"].cast(pa.string()), value_set=wanted)),
                       target.with_suffix(".part"))
        target.with_suffix(".part").rename(target)

    with HfFileSystem().open(path) as handle:
        meta = pq.ParquetFile(handle).metadata
    span = (pd.Timestamp(x, tz="UTC").timestamp() for x in (SPLITS["dev31"][0], f"{RELEASE}"))
    groups = _overlapping_row_groups(meta, *span)
    logger.info("reading %d of %d row groups", len(groups), meta.num_row_groups)
    with ThreadPoolExecutor(6) as pool:
        for n, _ in enumerate(pool.map(read, groups)):
            if n % 100 == 0:
                logger.info("%d row groups done", n)
    df = pd.concat([pd.read_parquet(raw / f"trades_{i}.parquet") for i in groups])
    df["market_id"] = df["market_id"].astype(str)
    df["datetime"] = pd.to_datetime(df["timestamp"].astype("int64"), unit="s", utc=True)
    return df.sort_values(["market_id", "block_number", "log_index"], kind="stable")


def select(markets: pd.DataFrame, trades: pd.DataFrame, n_markets: int) -> tuple[list[str], dict]:
    """Early-activity filter, then the env's minimum episode length.

    Bars run without gaps from the first trade to the last one before the scheduled end, so
    their number follows from two time stamps.
    """
    ends = markets.set_index("market_id")["end_date"]
    first = trades.groupby("market_id")["datetime"].min()
    early = trades["datetime"] < trades["market_id"].map(first) + pd.Timedelta("32h")
    counts = trades.loc[early].groupby("market_id").size()
    inside = trades[trades["datetime"] <= trades["market_id"].map(ends)]
    last = inside.groupby("market_id")["datetime"].max()
    bars = (last.dt.floor("1h") - first[last.index].dt.floor("1h")) // pd.Timedelta("1h") + 1
    active = set(counts.index[counts >= MIN_EARLY_TRADES])
    ordered = [m for m in markets["market_id"] if m in active]  # still in random order
    long_enough = set(bars.index[bars >= MIN_BARS])
    keep = [m for m in ordered if m in long_enough]
    return keep[:n_markets], {"candidates": len(markets), "active_early": len(ordered),
                              "long_enough": len(keep)}


def write_split(name: str, markets: pd.DataFrame, trades: pd.DataFrame, out: Path) -> dict:
    """Keep trades up to the scheduled end, plus the last one after it (for purging)."""
    ends = markets.set_index("market_id")["end_date"]
    own = trades[trades["market_id"].isin(ends.index)]
    late = own["datetime"] > own["market_id"].map(ends)
    own = pd.concat([own[~late], own[late].groupby("market_id").tail(1)])
    own = own.sort_values(["market_id", "block_number", "log_index"], kind="stable")
    keep, report = select(markets, own, SPLITS[name][2])
    own = own[own["market_id"].isin(keep)]
    codes = pd.factorize(pd.concat([own["maker"], own["taker"]]))[0]
    assert (codes >= 0).all(), "trade without a wallet"
    own = own.assign(maker_id=codes[: len(own)], taker_id=codes[len(own) :])
    assert own["price"].between(0.0, 1.0).all(), "price outside [0, 1]"
    (out / name).mkdir(parents=True, exist_ok=True)
    kept = markets[markets["market_id"].isin(keep)]
    kept.to_parquet(out / name / "markets.parquet", index=False)
    own[KEEP].to_parquet(out / name / "quant_sample.parquet", index=False)
    return report | {"markets": len(keep), "events": int(kept["event_id"].nunique()),
                     "trades": len(own), "wallets": int(codes.max()) + 1,
                     "example_questions": kept["question"].head(15).tolist()}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--raw", type=Path, default=Path("data/raw31"))
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub"):  # these log signed URLs
        logging.getLogger(noisy).setLevel(logging.WARNING)
    a.raw.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(REPO_ID, f"{RELEASE}/markets.parquet", repo_type="dataset",
                           revision=f"v{RELEASE}")
    drawn = {s: draw_markets(path, start, end) for s, (start, end, _) in SPLITS.items()}
    # An event can list markets in both periods. It then belongs to dev only.
    drawn["test31"] = drawn["test31"][~drawn["test31"]["event_id"].isin(drawn["dev31"]["event_id"])]
    trades = download(pd.concat(drawn.values())["market_id"].tolist(), a.raw)
    report = {s: write_split(s, m, trades, a.out) for s, m in drawn.items()}
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
