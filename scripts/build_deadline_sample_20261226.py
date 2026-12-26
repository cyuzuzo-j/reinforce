"""Sample markets that ask "will X happen by date D?", with D read from the question.

The dataset's ``end_date`` is sometimes moved after the event, so it is replaced by the
deadline in the question, which is public when the market is created.

    PYTHONPATH=. python scripts/build_deadline_sample_20261226.py --split dev --out data/dev
"""
from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import duckdb
import pandas as pd
from build_sample import REPO_ID, download_trades, select
from build_sample import parse_args as sampler_args
from huggingface_hub import hf_hub_download

logger = logging.getLogger("build_deadline_sample")
SPLITS = {"dev": ("2024-12-01", "2026-03-31"), "test": ("2026-04-08", "2026-12-22")}
SCORED = Path("docs/daily_plans/results_20261226/scored_before.txt")
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun",
          "jul", "aug", "sep", "oct", "nov", "dec"]
DEADLINE = re.compile(
    r"\b(by|before)\s+(?:the\s+)?(?:end\s+of\s+)?"
    r"(january|february|march|april|may|june|july|august|september|october|november|"
    r"december|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)\b\.?"
    r"(?:\s+(\d{1,2})(?:st|nd|rd|th)?\b)?(?:,?\s+(20\d\d))?", re.IGNORECASE)


def deadline(question: str, created: pd.Timestamp) -> pd.Timestamp:
    """End of the stated period in New York time, or NaT if no month is named."""
    m = DEADLINE.search(question)
    if m is None:
        return pd.NaT
    word, month, day, year = m.groups()
    month_no = MONTHS.index(month[:3].lower()) + 1
    local = created.tz_convert("America/New_York")
    year_no = int(year) if year else local.year + (month_no < local.month)
    try:
        start = pd.Timestamp(year_no, month_no, int(day or 1), tz="America/New_York")
    except ValueError:  # for example "June 31"
        return pd.NaT
    if word.lower() == "by":  # "by May 5" includes that day, "by May" the whole month
        start += pd.DateOffset(days=1) if day else pd.DateOffset(months=1)
    return start.tz_convert("UTC")


def candidates(path: str, start: str, end: str) -> pd.DataFrame:
    """Resolved Yes/No markets with a stated deadline 7 to 45 days after creation."""
    con = duckdb.connect()
    con.execute("SET timezone = 'UTC'")
    df = con.execute(
        """SELECT * EXCLUDE (id), CAST(id AS VARCHAR) AS market_id FROM read_parquet(?)
           WHERE closed = 1 AND lower(answer1) = 'yes'
             AND replace(replace(outcome_prices, '''', ''), '"', '') IN ('[1, 0]', '[0, 1]')
             AND created_at >= CAST(? AS TIMESTAMPTZ) AND created_at < CAST(? AS TIMESTAMPTZ)
             AND regexp_matches(lower(question), '\\b(by|before)\\b') ORDER BY id""",
        [path, start, end]).fetch_df()
    con.close()
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    df["dataset_end_date"] = pd.to_datetime(df["end_date"], utc=True)
    df["end_date"] = pd.to_datetime(
        [deadline(q, c) for q, c in zip(df["question"], df["created_at"], strict=True)],
        utc=True)
    life = df["end_date"] - df["created_at"]
    keep = life.between(pd.Timedelta("7D"), pd.Timedelta("45D"))
    # One day of slack: "by March 31" ends early on April 1 in UTC.
    return df[keep & (df["end_date"] <= pd.Timestamp(end, tz="UTC") + pd.Timedelta("1D"))]


def used_events(path: str) -> set[str]:
    """Events in the dev pool, or with a market scored on an earlier test split."""
    scored = SCORED.read_text().split()
    con = duckdb.connect()
    ids = con.execute("SELECT DISTINCT event_id FROM read_parquet(?) WHERE CAST(id AS VARCHAR) "
                      "IN (SELECT unnest(?))", [path, scored]).fetchall()
    con.close()
    return {str(i[0]) for i in ids} | set(candidates(path, *SPLITS["dev"])["event_id"].astype(str))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=list(SPLITS), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true", help="count candidates only")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub"):  # these log signed URLs
        logging.getLogger(noisy).setLevel(logging.WARNING)
    start, end = SPLITS[a.split]
    args = sampler_args(["--start", start, "--end", end, "--release", "2026-12-24",
                         "--n-markets", "100000"])
    path = hf_hub_download(REPO_ID, f"{args.release}/markets.parquet", repo_type="dataset",
                           revision=f"v{args.release}")
    markets = candidates(path, start, end)
    if a.split == "test":
        markets = markets[~markets["event_id"].astype(str).isin(used_events(path))]
    logger.info("%s: %d candidates, %d events", a.split, len(markets),
                markets["event_id"].nunique())
    if a.dry_run:
        return 0
    trades = download_trades(markets["market_id"].tolist(), args)
    keep = select(markets, trades, args)
    markets = markets[markets["market_id"].isin(keep)]
    trades = trades[trades["market_id"].isin(keep)]
    assert trades["price"].between(0.0, 1.0).all(), "price outside [0, 1]"
    assert not trades.isna().any().any(), "NaN in trades"
    a.out.mkdir(parents=True, exist_ok=True)
    markets.to_parquet(a.out / "markets.parquet", index=False)
    trades.to_parquet(a.out / "quant_sample.parquet", index=False)
    logger.info("wrote %d markets, %d trades", len(markets), len(trades))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
