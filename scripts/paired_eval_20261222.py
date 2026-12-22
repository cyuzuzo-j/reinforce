"""Held-out evaluation of the 2026-12-22 A/B with paired per-market differences.

One deterministic episode per held-out market and run, next to the flat and
buy-and-hold benchmarks. Intervals resample markets, after averaging seeds.

    python scripts/paired_eval_20261222.py --data trend --out trend_rl.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.execution import SimulatedVenue
from polymarket_gym.feed import HistoricalFeed
from polymarket_gym.training.splits import chronological_split

FEATURE = "implied_resolution_clock"


class BuyAndHold:
    """Always long, with the same ``predict`` signature as an SB3 model."""

    def predict(self, _obs: dict, deterministic: bool = True) -> tuple[int, None]:
        return 2, None


def rollout(model, env: PolymarketDirectionalEnv, market_id: str) -> dict:
    obs, info = env.reset(seed=0, options={"market_id": market_id})
    pvs, fills, held = [env.cfg.initial_cash], 0, 0
    for _ in range(int(info["n_bars"]) + 1):  # bounded: one step per bar + settlement
        action = int(model.predict(obs, deterministic=True)[0])
        obs, _, term, trunc, info = env.step(action)
        fills += int(info.get("last_fill_price") is not None)
        held += int(info["position_tokens"] > 0)
        pvs.append(float(info["pv"]))
        if term or trunc:
            break
    pv = np.asarray(pvs)
    steps = np.diff(pv) / pv[0]
    sd = steps.std()
    sharpe = float(steps.mean() / sd * np.sqrt(len(steps))) if sd > 1e-12 else 0.0
    return {"ret": pv[-1] / pv[0] - 1, "sharpe": sharpe, "fills": fills,
            "exposure": held / len(steps)}


def evaluate(job: tuple[str, str | None, tuple[str, ...]]) -> pd.DataFrame:
    """Score one run (or buy-and-hold when the model path is None) on the hold-out."""
    data, path, extra = job
    model = BuyAndHold() if path is None else PPO.load(path, device="cpu")
    cfg = EnvConfig(initial_cash=1.0, extra_features=extra)
    root = Path("data_synth") / data
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    ids = chronological_split(loader, cfg, 0.2)[1]
    env = PolymarketDirectionalEnv(cfg, HistoricalFeed(loader, cfg), SimulatedVenue())
    out = pd.DataFrame([rollout(model, env, mid) for mid in ids], index=ids)
    env.close()
    return out


def paired(treat: np.ndarray, base: np.ndarray) -> dict:
    diff = treat - base
    rng = np.random.default_rng(0)
    boot = diff[rng.integers(0, len(diff), (5000, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": round(float(diff.mean()), 4), "ci95": [round(lo, 4), round(hi, 4)]}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--arms", nargs=2, default=["treat", "base"], help="new arm, reference arm")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    jobs: dict = {"buy_and_hold": (a.data, None, ())}
    for arm in a.arms:
        extra = (FEATURE,) if arm == "treat" else ()
        for s in a.seeds:
            path = f"runs/20261222_{a.data}_{arm}_s{s}/final_model.zip"
            jobs[f"{arm}_s{s}"] = (a.data, path, extra)
    with ProcessPoolExecutor(a.workers) as pool:
        runs = dict(zip(jobs, pool.map(evaluate, jobs.values()), strict=True))
    res: dict = {"n_eval_markets": len(runs["buy_and_hold"])}
    res["runs"] = {k: {c: round(float(v[c].mean()), 4) for c in v} for k, v in runs.items()}
    new, ref = a.arms
    for col in ("ret", "sharpe"):
        arms = {arm: np.mean([runs[f"{arm}_s{s}"][col] for s in a.seeds], axis=0) for arm in a.arms}
        res[f"{new}_minus_{ref}_{col}"] = paired(arms[new], arms[ref])
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
