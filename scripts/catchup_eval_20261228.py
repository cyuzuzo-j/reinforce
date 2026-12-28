"""Score the sibling_catchup A/B on one split, with random and buy-and-hold references.

Uses the rollout and statistics of ``gap_eval_20261227.py``. ``--min-fill-usd`` refuses fills
in bars that trade less than that amount, a stricter rule than the environment's own.

    PYTHONPATH=. python scripts/catchup_eval_20261228.py --split test --out test.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gap_eval_20261227 as gap
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from polymarket_gym import spaces
from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.execution import FillResult, SimulatedVenue
from polymarket_gym.feed import Bar, HistoricalFeed
from polymarket_gym.training.splits import chronological_split

FEATURE = "sibling_catchup"
ROOTS = {"val": Path("data/dev28"), "test": Path("data/test28")}


class ThinBarVenue(SimulatedVenue):
    """Refuses every order whose fill bar trades less than ``min_usd``."""

    def __init__(self, min_usd: float) -> None:
        self.min_usd = min_usd

    def submit(self, action: int, next_bar: Bar, position_tokens: float, cash: float,
               cfg: EnvConfig) -> FillResult:
        if next_bar.volume_usd < self.min_usd:
            return FillResult.noop()
        return super().submit(action, next_bar, position_tokens, cash, cfg)


def make_env(arm: str, loader: MarketLoader, min_usd: float) -> PolymarketDirectionalEnv:
    cfg = EnvConfig(initial_cash=1.0, half_spread=0.005, fill_idle_bars=False,
                    extra_features=(FEATURE,) if arm == "cand" else ())
    return PolymarketDirectionalEnv(cfg, HistoricalFeed(loader, cfg), ThinBarVenue(min_usd))


def score_markets(job: tuple[Path, list[str], Path, float]) -> tuple[list, dict]:
    root, market_ids, runs, min_usd = job
    torch.set_num_threads(1)
    spaces._extra_features_block = gap._cached_block
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    models: dict = {("hold", 0): "hold"} | {("random", s): "random" for s in gap.SEEDS}
    models |= {(arm, s): PPO.load(runs / f"{arm}_s{s}/final_model.zip", device="cpu")
               for arm in gap.ARMS for s in gap.SEEDS}
    envs = {arm: make_env(arm, loader, min_usd) for arm in ("hold", "random", *gap.ARMS)}
    rows, daily = [], {}
    for mid in market_ids:
        gap._cache.clear()
        for (arm, seed), model in models.items():
            row, daily[arm, seed, mid] = gap.rollout(model, envs[arm], mid, seed)
            rows.append({"market": mid, "arm": arm, "seed": seed, **row})
    loader.close()
    return rows, daily


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=list(ROOTS), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--min-fill-usd", type=float, default=0.0)
    a = p.parse_args()
    root = ROOTS[a.split]
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    ids = loader.eligible_market_ids(EnvConfig())
    if a.split == "val":
        ids = chronological_split(loader, EnvConfig(), 0.2)[1]
    loader.close()
    jobs = [(root, sorted(ids)[i::16], a.runs, a.min_fill_usd) for i in range(min(16, len(ids)))]
    rows, daily = [], {}
    with ProcessPoolExecutor(4) as pool:
        for r, d in pool.map(score_markets, jobs):
            rows += r
            daily |= d
    df = pd.DataFrame(rows)
    df.to_csv(a.out.with_suffix(".csv"), index=False, float_format="%.6g")
    events = pd.read_parquet(root / "markets.parquet").set_index("market_id")["event_id"]
    res = {"split": a.split, "min_fill_usd": a.min_fill_usd, "n_markets": len(ids),
           "n_events": int(events.loc[ids].nunique())}
    res |= gap.summarise(df, daily, events)
    # Share of each arm's gap that one market explains, because outliers decided earlier runs.
    wide = df.pivot_table(index="market", columns="arm", values="ret")
    diff = (wide["cand"] - wide["base"]).sort_values(key=np.abs, ascending=False)
    res["largest_market_gaps"] = diff.head(5).round(4).to_dict()
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
