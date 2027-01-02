"""Mechanism, drift, tails and capacity of ``combo_demand`` on dev and test. Post hoc.

Run only after the test split was scored. It explains the result and decides nothing.

    PYTHONPATH=. python scripts/combo_risk_20270102.py --out risk.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import combo_gate_20270102 as gate
import numpy as np
import pandas as pd

from polymarket_gym.combo_flow import COMBO_COLUMNS, combo_columns
from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars

NAME = gate.NAME


def tails(part: pd.DataFrame, chosen: pd.Series) -> dict:
    """What a buyer of YES gets after ``chosen`` bars, before costs."""
    g = part[chosen]
    out = {h: gate.mean_ci(g[h], g["match"]) for h in ("fwd24", "fwd_payoff")}
    first = g.groupby("market").first()
    return out | {
        "markets": len(first), "mean_entry": round(float(g["entry"].mean()), 3),
        "share_of_markets_settling_at_0": round(
            float(np.isclose(first["fwd_payoff"] + first["entry"], 0, atol=1e-3).mean()), 3),
        "fall_over_10c_in_24_bars": round(float((g["fwd24"] < -0.10).mean()), 4),
        "rise_over_10c_in_24_bars": round(float((g["fwd24"] > 0.10).mean()), 4),
        "fill_bar_under_100_usd": round(float((g["fill_usd"] < 100).mean()), 3)}


def same_bar(root: Path) -> dict:
    """Does net demand in a bar go with the price change in that bar, before it, or after it?"""
    cfg, rows = EnvConfig(), []
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    own = dict(list(pd.read_parquet(root / "quant_sample.parquet").groupby("market_id")))
    match = pd.read_parquet(root / "markets.parquet").set_index("market_id")["match"]
    for mid, trades in own.items():
        bars = build_bars(trades, cfg.bar_size, loader.load_meta(mid)["end_date"], cfg.price_eps)
        legs = combo_columns(loader.load_combo_legs(mid), bars.index, cfg.bar_size)
        d = bars["close"].diff()
        net = legs["combo_yes"] - legs["combo_no"]
        rows.append(pd.DataFrame({"sign": np.sign(net), "n": legs[COMBO_COLUMNS].sum(axis=1),
                                  "same": d, "before": d.shift(1), "after": d.shift(-1),
                                  "match": match[mid]}))
    loader.close()
    df = pd.concat(rows).query("n >= 3 and sign != 0").dropna()
    return {k: gate.mean_ci(df[k] * df["sign"], df["match"]) for k in ("before", "same", "after")}


def describe(part: pd.DataFrame, root: Path) -> dict:
    """Everything the report quotes for one sample."""
    near = part["hours_left"] <= 24
    full = [*gate.CONTROLS, NAME]
    return {
        "bars": len(part), "markets": int(part["market"].nunique()),
        "feature_mean_sd": [round(float(v), 4) for v in (part[NAME].mean(), part[NAME].std())],
        "explained_by_controls": gate.explained(part),
        "spearman_with_price": round(float(part[[NAME, "close"]].corr("spearman").iloc[0, 1]), 3),
        "combos_24h_quantiles_50_90_99": part["combos_24h"].quantile([0.5, 0.9, 0.99]).tolist(),
        "fwd24": gate.slopes(part, part[["fwd24"]].to_numpy(), gate.CONTROLS)[0],
        "fwd24_last_day": gate.slopes(part[near], part.loc[near, ["fwd24"]].to_numpy(),
                                      gate.CONTROLS)[0],
        "fwd24_rank_based": gate.slopes(
            part[full].rank(pct=True).assign(match=part["match"]),
            part[["fwd24"]].rank(pct=True).to_numpy(), gate.CONTROLS)[0],
        "price_change_toward_demand_bars_with_3_combos": same_bar(root),
        "above_0.5": tails(part, part[NAME] > 0.5),
        "below_-0.5": tails(part, part[NAME] < -0.5),
        "near_zero": tails(part, part[NAME].abs() <= 0.05),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", choices=["dev", "test"])
    a = p.parse_args()
    res = {}
    for s in [a.only] if a.only else ["dev", "test"]:
        root = a.data_dir / f"{s}0102"
        ids = pd.read_parquet(root / "markets.parquet")["market_id"].tolist()
        res[s] = describe(gate.load(root, {s: ids}), root)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
