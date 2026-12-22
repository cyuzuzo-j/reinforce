"""Build a purged train+validation / test sample from the real Polymarket release.

The dataset moved into dated release folders, so ``build_sample.py`` (root-level
paths) no longer works. This script reads only the needed columns and months of
the remote ``quant.parquet`` and writes two directories in ``MarketLoader`` format:

    <out>/dev   train and validation markets (consumed by scripts/train.py)
    <out>/test  test markets, never read by train.py

Splits are disjoint in calendar time: every bar of one split ends at least
seven days before the first trade of the next. One market is kept per event.

    python scripts/build_real_sample_20261222.py --markets markets.parquet --out data/real
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import pandas as pd

RELEASE = "https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data/resolve/v2026-12-14/2026-12-14"
# split -> (earliest first trade, latest end_date, number of markets)
SPLITS = {
    "train": ("2024-01-01", "2025-03-01", 400),
    "val": ("2025-03-08", "2025-06-01", 100),
    "test": ("2025-06-08", "2025-10-01", 200),
}
MIN_BARS, MAX_BARS, MAX_TRADES, MIN_VOLUME = 200, 1000, 50_000, 10_000.0


def candidates(con: duckdb.DuckDBPyConnection, markets: str) -> pd.DataFrame:
    """Cleanly resolved markets above the repository's default volume floor."""
    return con.execute(
        """
        SELECT id AS market_id, question, end_date, closed, outcome_prices, volume, event_id
        FROM read_parquet(?)
        WHERE closed = 1 AND volume >= ? AND event_id IS NOT NULL
          AND replace(outcome_prices, '''', '"') IN ('["1", "0"]', '["0", "1"]')
          AND end_date >= '2024-01-08' AND end_date < '2025-10-01'
          AND end_date - created_at >= INTERVAL 8 DAY
        """,
        [markets, MIN_VOLUME],
    ).df()


def fetch_trades(con: duckdb.DuckDBPyConnection, cand: pd.DataFrame, cache: Path) -> None:
    """Download the candidates' trades up to each market's end_date."""
    con.register("cand", cand[["market_id", "end_date"]])
    con.execute(
        f"""
        COPY (
          SELECT q.market_id, to_timestamp(q.timestamp::BIGINT) AS datetime, q.price,
                 q.usd_amount, q.token_amount
          FROM read_parquet('{RELEASE}/quant.parquet') q JOIN cand USING (market_id)
          WHERE q.timestamp >= epoch(TIMESTAMP '2024-01-01')::BIGINT
            AND q.timestamp < epoch(TIMESTAMP '2025-10-01')::BIGINT
            AND to_timestamp(q.timestamp::BIGINT) <= cand.end_date
        ) TO '{cache}' (FORMAT parquet)
        """
    )


def assign_splits(con: duckdb.DuckDBPyConnection, cand: pd.DataFrame, cache: Path,
                  seed: int) -> pd.DataFrame:
    """Pick one market per event and place it in the split that contains it fully."""
    stats = con.execute(
        "SELECT market_id, min(datetime) AS first, max(datetime) AS last, count(*) AS n_trades "
        "FROM read_parquet(?) GROUP BY market_id", [str(cache)]
    ).df()
    df = cand.merge(stats, on="market_id")
    df["bars"] = (df["last"].dt.floor("h") - df["first"].dt.floor("h")) / pd.Timedelta("1h") + 1
    # At least one trade per bar on average: the simulator fills at carried-forward
    # prices in empty bars, which is unrealistic in markets that barely trade.
    liquid = df["n_trades"].between(df["bars"], MAX_TRADES)
    df = df[df["bars"].between(MIN_BARS, MAX_BARS) & liquid]
    picked = []
    for name, (start, end, n) in SPLITS.items():
        lo, hi = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
        # The first possible trade in the data is `lo` for train: skip truncated markets.
        lo_first = lo + pd.Timedelta("1D") if name == "train" else lo
        part = df[(df["first"] >= lo_first) & (df["end_date"] < hi)].sort_values("market_id")
        part = part.sample(frac=1.0, random_state=seed).drop_duplicates("event_id")
        print(f"{name}: {len(part)} eligible events, keeping {min(n, len(part))}")
        picked.append(part.head(n).assign(split=name))
    out = pd.concat(picked, ignore_index=True)
    assert out["market_id"].is_unique, "a market is in two splits"
    assert out["event_id"].is_unique, "an event is in two splits"
    return out


def write(con: duckdb.DuckDBPyConnection, chosen: pd.DataFrame, cache: Path, out: Path) -> None:
    for name, splits in {"dev": ("train", "val"), "test": ("test",)}.items():
        target = out / name
        target.mkdir(parents=True, exist_ok=True)
        part = chosen[chosen["split"].isin(splits)]
        part.to_parquet(target / "markets.parquet", index=False)
        con.register("part", part[["market_id"]])
        con.execute(
            f"COPY (SELECT q.* FROM read_parquet('{cache}') q JOIN part USING (market_id) "
            f"ORDER BY market_id, datetime) TO '{target / 'quant_sample.parquet'}' "
            "(FORMAT parquet, ROW_GROUP_SIZE 20000)"
        )
    cols = ["market_id", "event_id", "split", "bars", "n_trades"]
    manifest = {"release": RELEASE, "splits": SPLITS, "markets": chosen[cols].to_dict("records")}
    (out / "manifest.json").write_text(json.dumps(manifest) + "\n")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--markets", required=True, help="local copy of the release markets.parquet")
    p.add_argument("--out", type=Path, default=Path("data/real"))
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs; SET threads = 16; SET TimeZone = 'UTC'")
    cand = candidates(con, a.markets)
    print(f"{len(cand)} candidate markets")
    cache = a.out / "candidate_trades.parquet"
    if not cache.exists():
        fetch_trades(con, cand, cache)
    chosen = assign_splits(con, cand, cache, a.seed)
    write(con, chosen, cache, a.out)
    print(chosen.groupby("split")[["bars", "n_trades"]].describe().T.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
