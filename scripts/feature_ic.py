"""Model-free diagnostic: rank IC of causal features vs forward log-odds return.

For each market, bars are built exactly as the env builds them; the target is
the one-bar-ahead log-odds return ``shift(-1)``. Features are computed from
the full bar history with the registered (causal) transforms, so the only
forward-looking quantity is the target. Markets are grouped by the
chronological train/eval split.

Usage:
    python scripts/feature_ic.py --data-dir data --features logit_velocity_z log_return_momentum
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars
from polymarket_gym.features.registry import build as build_features
from polymarket_gym.training.splits import chronological_split


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--features", nargs="+", default=["logit_velocity_z", "log_return_momentum"])
    p.add_argument("--out-json", type=Path, default=None)
    return p.parse_args(argv)


def _market_frame(loader: MarketLoader, mid: str, cfg: EnvConfig, names: list[str]) -> pd.DataFrame:
    meta = loader.load_meta(mid)
    bars = build_bars(loader.load_trades(mid), cfg.bar_size, meta["end_date"], cfg.price_eps)
    out = bars.copy()
    for f in build_features(names):
        out = f.apply(out, bars)
    p = bars["close"].clip(1e-4, 1 - 1e-4)
    out["target"] = np.log(p / (1 - p)).diff().shift(-1)  # forward return
    return out.dropna(subset=["target"])


def _ic(df: pd.DataFrame, names: list[str]) -> dict[str, float]:
    # Spearman = Pearson on ranks (avoids the optional scipy dependency).
    target_rank = df["target"].rank()
    return {n: float(df[n].rank().corr(target_rank)) for n in names}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = EnvConfig()
    loader = MarketLoader(args.data_dir / "markets.parquet", args.data_dir / "quant_sample.parquet")
    train_ids, eval_ids = chronological_split(loader, cfg)
    questions = loader._markets.set_index("market_id")["question"]
    report: dict[str, dict[str, float]] = {}
    for split, ids in (("train", train_ids), ("eval", eval_ids)):
        frames = {mid: _market_frame(loader, mid, cfg, args.features) for mid in ids}
        for kind in ("null", "ar1", "all"):
            sel = [f for m, f in frames.items() if kind == "all" or f" {kind} " in questions[m]]
            if sel:
                report[f"{split}/{kind}"] = _ic(pd.concat(sel), args.features)
    loader.close()
    assert report, "no IC computed"
    print(json.dumps(report, indent=2))
    if args.out_json is not None:
        args.out_json.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
