"""Post hoc: gate slopes for weather and all other markets, after the test split was scored.

The 2-day minimum life let daily temperature markets dominate the sample, which the plan did
not foresee.

    PYTHONPATH=. python scripts/informed_subgroups_20261230.py --out subgroups.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from informed_gate_20261230 import load, slopes

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    res: dict = {}
    for split in ("dev30", "test30"):
        root = Path("data") / split
        loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
        ids = loader.eligible_market_ids(EnvConfig())
        loader.close()
        questions = pd.read_parquet(root / "markets.parquet").set_index("market_id")["question"]
        weather = questions.str.contains("temperature", case=False)
        df = load(root, {split: ids})
        df = df[df["fillable"]].reset_index(drop=True)
        is_weather = df["market"].map(weather)
        res[split] = {}
        for name, part in (("weather", df[is_weather]), ("other", df[~is_weather])):
            part = part.reset_index(drop=True)
            res[split][name] = {"n_markets": int(part["market"].nunique()), "n_bars": len(part),
                                "fwd24": slopes(part, part[["fwd24"]].to_numpy())[0]}
        res[split]["share_weather_markets"] = round(float(weather.mean()), 4)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
