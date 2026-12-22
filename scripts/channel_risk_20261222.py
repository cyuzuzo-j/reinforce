"""Dev-split risk measurements behind the case against logit_channel_position.

    python scripts/channel_risk_20261222.py --out risk.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars
from polymarket_gym.features.logit_channel import LogitChannelPosition


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/real/dev"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cfg = EnvConfig()
    loader = MarketLoader(a.root / "markets.parquet", a.root / "quant_sample.parquet")
    split = pd.read_parquet(a.root / "markets.parquet").set_index("market_id")["split"]
    frames = []
    for mid in split.index:
        end = loader.load_meta(mid)["end_date"]
        b = build_bars(loader.load_trades(mid), cfg.bar_size, end, cfg.price_eps)
        entry = b["open"].shift(-1)
        d = pd.DataFrame({
            "split": split[mid], "x": LogitChannelPosition().compute(b), "entry": entry,
            "ret24": b["close"].shift(-24) / entry - 1,
            "stale_fill": b["n_trades"].shift(-1) == 0,
            "short_history": np.arange(len(b)) < LogitChannelPosition().window - 1,
        })
        frames.append(d.iloc[cfg.lookback - 1 : -1])
    loader.close()
    df = pd.concat(frames, ignore_index=True)
    res = {}
    for name, g in df.groupby("split"):
        groups = {"top": g["x"] > 0.9, "middle": g["x"].abs() <= 0.9, "bottom": g["x"] < -0.9}
        res[name] = {
            "stale_fill_share": round(g["stale_fill"].mean(), 3),
            "window_not_full_share": round(g["short_history"].mean(), 3),
            "feature_mean": round(float(g["x"].mean()), 3),
            "feature_sd": round(float(g["x"].std()), 3),
        }
        for k, mask in groups.items():
            r = g.loc[mask & (g["entry"] >= 0.05), "ret24"].dropna()
            res[name][k] = {
                "share_of_bars": round(mask.mean(), 3), "n_entry_ge_5c": len(r),
                "mean_ret24": round(r.mean(), 4), "p01_ret24": round(r.quantile(0.01), 3),
                "p_loss_over_50pct": round((r < -0.5).mean(), 4),
            }
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
