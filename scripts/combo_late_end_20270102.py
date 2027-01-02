"""How much play is left in the samples? Post hoc check of the rule that drops some leagues.

    PYTHONPATH=.:scripts python scripts/combo_late_end_20270102.py --out late_end.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import combo_gate_20270102 as gate
import pandas as pd


def check(name: str) -> dict:
    """Share of markets decided at ``end_date`` by league, and the gate without those leagues."""
    root = Path("data") / name
    markets = pd.read_parquet(root / "markets.parquet").set_index("market_id")
    trades = pd.read_parquet(root / "quant_sample.parquet")
    inside = trades[trades["datetime"] <= trades["market_id"].map(markets["end_date"])]
    last = inside.groupby("market_id")["price"].last()
    league = markets["match"].str.split("-").str[0]
    decided = ((last < 0.05) | (last > 0.95)).reindex(markets.index)
    by = decided.groupby(league).agg(["size", "mean"])
    odd = by[by["mean"] > 0.5]
    df = gate.load(root, {name: markets.index.tolist()})
    clean = df[~df["market"].map(league).isin(odd.index)]
    return {"decided_at_end": round(float(decided.mean()), 3),
            "leagues_over_half": odd.round(3).to_dict("index"),
            "markets_in_them": int(odd["size"].sum()),
            "fwd24_sd_without_them": round(float(clean["fwd24"].std()), 4),
            "fwd24_slope_without_them": gate.slopes(
                clean, clean[["fwd24"]].to_numpy(), gate.CONTROLS)[0]}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    res = {name: check(name) for name in ("dev0102", "test0102")}
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
