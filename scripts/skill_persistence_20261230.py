"""Does a wallet's record in months M-2 and M-1 predict its result in month M? Dev months only.

    PYTHONPATH=. python scripts/skill_persistence_20261230.py --out persistence.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from build_sample import REPO_ID
from build_skill_sample_20261230 import MONTHS, RELEASE, rated_markets
from huggingface_hub import hf_hub_download

from polymarket_gym.wallet_skill import MIN_EVENTS, MIN_T, wallet_scores


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("data/raw30"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    path = hf_hub_download(REPO_ID, f"{RELEASE}/markets.parquet", repo_type="dataset",
                           revision=f"v{RELEASE}")
    con, res = duckdb.connect(), {}
    con.register("rated", rated_markets(path))
    con.execute(f"""CREATE TABLE f AS SELECT month, market_id, event_id, wallet,
        sum(net) AS net, sum(cost) AS cost, sum(gross) AS gross
        FROM read_parquet('{a.raw}/flows_*.parquet') JOIN rated USING (market_id)
        WHERE month < DATE '2026-10-01' GROUP BY ALL""")
    con.execute(f"""CREATE TABLE l AS SELECT * FROM read_parquet('{a.raw}/last_*.parquet')
        WHERE month < DATE '2026-10-01'""")
    for month in MONTHS["dev30"]:
        past = pd.read_parquet(a.raw / f"scores_{month}.parquet")
        after = wallet_scores(con, con.table("f"), con.table("l"),
                              pd.Timestamp(month) + pd.DateOffset(months=1), n_months=1)
        both = past.merge(after, on="wallet", suffixes=("_past", "_next"))
        both = both[(both["n_events_past"] >= MIN_EVENTS) & (both["n_events_next"] >= 5)]
        good = both["t_past"] >= MIN_T
        row = {"n_wallets": len(both), "n_skilled": int(good.sum()),
               "spearman_mean_r": round(float(both["mean_r_past"].corr(
                   both["mean_r_next"], method="spearman")), 4)}
        for name, g in (("skilled", both[good]), ("placebo", both[~good])):
            m = g["mean_r_next"]
            row[f"{name}_next_month_cents_per_token"] = round(100 * float(m.mean()), 3)
            row[f"{name}_se"] = round(100 * float(m.std() / np.sqrt(len(m))), 3)
        res[month] = row
    con.close()
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
