"""Subgroups, drift and tails of ``series_bias`` on dev and test. Post hoc.

Run only after the test split was scored. It explains the result and decides nothing.

    PYTHONPATH=. python scripts/series_risk_20270101.py --out risk.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import series_gate_20270101 as gate

NAME, FULL = gate.NAME, [*gate.CONTROLS, gate.NAME]
COINS = r"^(?:what price will )?(?:bitcoin|ethereum|solana|xrp|bnb|dogecoin|hyperliquid)\b"


def tails(part: pd.DataFrame, chosen: pd.Series) -> dict:
    """What a buyer of YES gets at the payoff after ``chosen`` entries."""
    g = part[chosen]
    return gate.mean_ci(g["fwd_payoff"], part) | {
        "total_loss": round(float((g["payoff"] == 0).mean()), 4),
        "mean_entry": round(float(g["entry"].mean()), 4),
        "fill_bar_under_100_usd": round(float((g["entry_usd"] < 100).mean()), 4),
        "largest_series_share": round(float(g["series"].value_counts(normalize=True).iloc[0]), 3)}


def by_month(part: pd.DataFrame) -> dict:
    """Mean bias of the largest coin series per month of creation, to show drift."""
    coin = part[part["series"] == "bitcoin above on @ #"]
    g = coin.groupby(coin["created_at"].dt.strftime("%Y-%m"))
    return {m: {"n": len(x), "mean_bias": round(float(x["listing_bias"].mean()), 3),
                "mean_payoff_gain": round(float(x["fwd_payoff"].mean()), 3)} for m, x in g}


def fair_reversal_rate(part: pd.DataFrame, n: int = 200) -> float:
    """How often fair payoffs give an event interval below 0, the sign that was observed."""
    entry = part["entry"].to_numpy()[:, None]
    y = (np.random.default_rng(2).random((len(part), n)) < entry) - entry
    top = np.percentile(gate.slopes(part, y, FULL, "event_id")[1], 97.5, axis=0)
    return round(float((top < 0).mean()), 3)


def describe(part: pd.DataFrame) -> dict:
    coin = part["series"].str.contains(COINS)
    return {
        "markets": len(part), "share_coin_price_questions": round(float(coin.mean()), 3),
        "slope_all": gate.slope(part, "fwd_payoff", FULL),
        "fair_draws_with_interval_below_0": fair_reversal_rate(part),
        "slope_coin_price_questions": gate.slope(part[coin], "fwd_payoff", FULL),
        "slope_other_questions": gate.slope(part[~coin], "fwd_payoff", FULL),
        "feature_sd": round(float(part[NAME].std()), 4),
        "bias_quantiles_5_50_95": np.percentile(part["listing_bias"], [5, 50, 95]).round(3).tolist(),
        "spearman": part[[NAME, *gate.CONTROLS]].corr("spearman")[NAME].drop(NAME).round(3).to_dict(),
        "explained_by_controls": gate.explained(part),
        "above_0.01": tails(part, part[NAME] > 0.01),
        "below_-0.01": tails(part, part[NAME] < -0.01),
        "bitcoin_above_by_month": by_month(part),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    res = {s: describe(gate.frame(a.data_dir / f"{s}0101/pool.parquet")) for s in ("dev", "test")}
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
