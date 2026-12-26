"""Score the deadline_decay A/B on one split, with random and buy-and-hold references.

One deterministic episode per market and seed. Intervals resample whole events after
averaging the seeds of an arm. The spread across seeds is reported separately.

    PYTHONPATH=. python scripts/decay_eval_20261226.py --split test --out test.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from polymarket_gym import spaces
from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.feed import HistoricalFeed
from polymarket_gym.training.splits import chronological_split

FEATURE = "deadline_decay"
ARMS = ("base", "cand")
SEEDS = range(5)
_compute_block = spaces._extra_features_block
_cache: dict = {}


def _cached_block(history: list, cfg: EnvConfig, end: pd.Timestamp) -> np.ndarray:
    """The block depends only on the market and the bar, so seeds can share it."""
    key = len(history)
    if key not in _cache:
        _cache[key] = _compute_block(history, cfg, end)
    return _cache[key]


def config(arm: str, half_spread: float) -> EnvConfig:
    extra = (FEATURE,) if arm == "cand" else ()
    return EnvConfig(initial_cash=1.0, extra_features=extra, half_spread=half_spread,
                     fill_idle_bars=False)


def choose(model, obs: dict, rng: np.random.Generator) -> int:
    if isinstance(model, PPO):
        return int(model.predict(obs, deterministic=True)[0])
    return 2 if model == "hold" else int(rng.integers(3))


def rollout(model, env: PolymarketDirectionalEnv, market_id: str,
            seed: int) -> tuple[dict, pd.Series]:
    """Play one market. Returns summary numbers and profit per calendar day."""
    rng = np.random.default_rng([seed, int(market_id)])
    obs, info = env.reset(seed=0, options={"market_id": market_id})
    pvs, stamps, fills, held, longshot = [1.0], [], 0, 0, 0.0
    entry = None
    for _ in range(int(info["n_bars"]) + 1):  # bounded: one step per bar + settlement
        before = env._cash if env._position_tokens == 0 else None
        obs, _, term, _, info = env.step(choose(model, obs, rng))
        stamps.append(env.feed.history()[-1].ts)
        pvs.append(float(info["pv"]))
        fills += int(info.get("last_fill_price") is not None)
        held += int(info["position_tokens"] > 0)
        if before is not None and info["position_tokens"] > 0:
            entry = (info["last_fill_price"], before)
        elif entry is not None and info["position_tokens"] == 0:
            longshot += (info["cash"] - entry[1]) * (entry[0] < 0.05)
            entry = None
        if term:
            break
    assert term, f"episode for {market_id} did not settle"
    pnl = pd.Series(np.diff(pvs), index=pd.DatetimeIndex(stamps).floor("D"))
    row = {"ret": pvs[-1] - 1.0, "fills": fills, "exposure": held / len(stamps),
           "pnl_entry_below_5c": longshot}
    return row, pnl.groupby(level=0).sum()


def score_markets(job: tuple[Path, list[str], Path, float]) -> tuple[list, dict]:
    root, market_ids, runs, half_spread = job
    torch.set_num_threads(1)
    spaces._extra_features_block = _cached_block
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    models: dict = {("hold", 0): "hold"} | {("random", s): "random" for s in SEEDS}
    for arm in ARMS:
        for s in SEEDS:
            models[arm, s] = PPO.load(runs / f"{arm}_s{s}/final_model.zip", device="cpu")
    envs = {}
    for arm in ("hold", "random", *ARMS):
        cfg = config(arm, half_spread)
        envs[arm] = PolymarketDirectionalEnv(cfg, HistoricalFeed(loader, cfg))
    rows, daily = [], {}
    for mid in market_ids:
        _cache.clear()
        for (arm, seed), model in models.items():
            row, daily[arm, seed, mid] = rollout(model, envs[arm], mid, seed)
            rows.append({"market": mid, "arm": arm, "seed": seed, **row})
    loader.close()
    return rows, daily


def sharpe(x: np.ndarray, axis: int = -1) -> np.ndarray:
    sd = x.std(axis=axis)
    return np.where(sd > 1e-12, x.mean(axis=axis) / np.where(sd > 1e-12, sd, 1.0), 0.0)


def ci(x: np.ndarray) -> list[float]:
    return np.percentile(x, [2.5, 97.5]).round(4).tolist()


def event_weights(events: pd.Series, n_boot: int = 5000) -> np.ndarray:
    """Bootstrap market weights: whole events are drawn with replacement."""
    codes, uniques = pd.factorize(events)
    rng = np.random.default_rng(0)
    draws = rng.multinomial(len(uniques), np.full(len(uniques), 1 / len(uniques)), n_boot)
    return draws[:, codes].astype(float)


def wmean(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return (w @ x) / w.sum(1)


def wsharpe(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    m = wmean(x, w)
    sd = np.sqrt(np.maximum(wmean(x * x, w) - m * m, 0.0))
    return np.where(sd > 1e-9, m / np.where(sd > 1e-9, sd, 1.0), 0.0)


def summarise(rows: pd.DataFrame, daily: dict, events: pd.Series) -> dict:
    """Per-run table, and candidate minus baseline with event-bootstrap intervals."""
    markets = sorted(rows["market"].unique())
    w = event_weights(events.loc[markets])
    days = pd.date_range(min(p.index[0] for p in daily.values()),
                         max(p.index[-1] for p in daily.values()), freq="D")
    runs, ret, port = {}, {}, {}
    for (arm, seed), g in rows.groupby(["arm", "seed"]):
        g = g.set_index("market").loc[markets]
        r = g["ret"].to_numpy()
        pnl = np.stack([daily[arm, seed, m].reindex(days, fill_value=0.0) for m in markets])
        ret.setdefault(arm, []).append(r)
        port.setdefault(arm, []).append(pnl)
        runs[f"{arm}_s{seed}"] = {
            "mean_ret": round(r.mean(), 4), "mean_ret_ci95": ci(wmean(r, w)),
            "median_ret": round(float(np.median(r)), 4), "sd_ret": round(r.std(), 4),
            "sharpe_markets": round(float(sharpe(r)), 4),
            "sharpe_daily_ann": round(float(sharpe(pnl.sum(0)) * np.sqrt(365)), 3),
            "share_traded": round(float((g["fills"] > 0).mean()), 3),
            "fills": round(g["fills"].mean(), 2), "exposure": round(g["exposure"].mean(), 3),
            "share_lost_over_90pct": round(float((r < -0.9).mean()), 3),
            "total_pnl": round(r.sum(), 3),
            "pnl_entry_below_5c": round(g["pnl_entry_below_5c"].sum(), 3),
        }
    res: dict = {"runs": runs}
    diff = np.mean(ret["cand"], axis=0) - np.mean(ret["base"], axis=0)
    res["cand_minus_base_mean_ret"] = [round(diff.mean(), 4), ci(wmean(diff, w))]
    top = np.argsort(np.abs(diff))[:-5]
    res["cand_minus_base_mean_ret_without_5_largest_gaps"] = round(diff[top].mean(), 4)
    gap = [float(sharpe(c) - sharpe(b)) for c, b in zip(ret["cand"], ret["base"], strict=True)]
    boot = {a: np.mean([wsharpe(r, w) for r in ret[a]], axis=0) for a in ("base", "cand")}
    res["cand_minus_base_sharpe_markets"] = [
        round(np.mean(gap), 4), ci(boot["cand"] - boot["base"])]
    seed_gap = np.mean(ret["cand"], axis=1) - np.mean(ret["base"], axis=1)
    res["mean_ret_gap_by_seed"] = np.round(seed_gap, 4).tolist()
    res["mean_ret_gap_seed_se"] = round(seed_gap.std(ddof=1) / np.sqrt(len(seed_gap)), 4)
    res["sharpe_gap_by_seed"] = np.round(gap, 4).tolist()
    ann = {a: np.mean([sharpe(w @ p) for p in port[a]], axis=0) for a in ("base", "cand")}
    point = {a: np.mean([sharpe(p.sum(0)) for p in port[a]]) for a in ("base", "cand")}
    scale = np.sqrt(365)
    res["cand_minus_base_sharpe_daily_ann"] = [
        round((point["cand"] - point["base"]) * scale, 3), ci((ann["cand"] - ann["base"]) * scale)]
    return res


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--half-spread", type=float, default=0.005)
    a = p.parse_args()
    root = Path("data") / ("test" if a.split == "test" else "dev")
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    ids = loader.eligible_market_ids(EnvConfig())
    if a.split == "val":
        ids = chronological_split(loader, EnvConfig(), 0.2)[1]
    loader.close()
    jobs = [(root, sorted(ids)[i::16], a.runs, a.half_spread) for i in range(min(16, len(ids)))]
    rows, daily = [], {}
    with ProcessPoolExecutor(4) as pool:
        for r, d in pool.map(score_markets, jobs):
            rows += r
            daily |= d
    df = pd.DataFrame(rows)
    df.to_csv(a.out.with_suffix(".csv"), index=False, float_format="%.6g")
    events = pd.read_parquet(root / "markets.parquet").set_index("market_id")["event_id"]
    res = {"split": a.split, "half_spread": a.half_spread, "n_markets": len(ids), "n_events": int(events.loc[ids].nunique())}
    res |= summarise(df, daily, events)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
