"""How often does a single trade decide ``taker_size_skew``, and does the feature drift?

Reads features and later prices of the dev and test markets. Diagnostic only.

    PYTHONPATH=. python scripts/skew_risk_20261225.py --out risk.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars
from polymarket_gym.features.taker_size_skew import TakerSizeSkew


def market_frame(job: tuple[Path, str]) -> pd.DataFrame:
    root, market = job
    cfg = EnvConfig()
    loader = MarketLoader(root / "markets.parquet", root / "quant_sample.parquet")
    trades, end = loader.load_trades(market), loader.load_meta(market)["end_date"]
    loader.close()
    bars = build_bars(trades, cfg.bar_size, end, cfg.price_eps)
    hour = pd.to_datetime(trades["datetime"], utc=True).dt.floor("1h")
    largest = trades["token_amount"].abs().groupby(hour).max().reindex(bars.index).fillna(0.0)
    volume = bars["volume_tokens"].rolling(24, min_periods=1).sum()
    out = pd.DataFrame({
        "skew": TakerSizeSkew().compute(bars),
        "top_share": largest.rolling(24, min_periods=1).max() / volume.where(volume > 1e-6),
        "n": bars["n_trades"].rolling(24, min_periods=1).sum(),
        "close": bars["close"],
        "drop": (bars["close"].shift(-24) - bars["open"].shift(-1) < -0.2).where(
            bars["close"].shift(-24).notna()),
    })
    return out.iloc[cfg.lookback - 1 :]


def summarise(d: pd.DataFrame) -> dict:
    strong, one_sided = d["skew"].abs() > 0.6, d["top_share"] > 0.5
    mid = d["close"].between(0.3, 0.9)
    levels = {"skew>0.4": d["skew"] > 0.4, "|skew|<0.1": d["skew"].abs() < 0.1,
              "skew<-0.4": d["skew"] < -0.4}
    return {
        "n_bars": len(d), "mean": round(d["skew"].mean(), 4), "sd": round(d["skew"].std(), 4),
        "share_windows_without_trades": round((d["n"] == 0).mean(), 4),
        "share_bars_one_trade_over_half_of_volume": round(one_sided.mean(), 4),
        "same_when_abs_skew_over_0.6": round(one_sided[strong].mean(), 4),
        "share_falling_over_20c_in_24h_at_price_0.3_to_0.9": {
            k: [int(d.loc[mid & m, "drop"].count()),
                round(float(d.loc[mid & m, "drop"].astype(float).mean()), 4)]
            for k, m in levels.items()},
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    res = {}
    with ProcessPoolExecutor(4) as pool:
        for name in ("dev", "test"):
            root = Path("data") / name
            ids = pd.read_parquet(root / "markets.parquet")["market_id"].astype(str)
            res[name] = summarise(pd.concat(
                pool.map(market_frame, [(root, m) for m in ids], chunksize=16)))
    runs = json.loads((a.out.parent / "test.json").read_text())["runs"]
    gaps = np.array([runs[f"cand_s{s}"]["mean_ret"] - runs[f"base_s{s}"]["mean_ret"]
                     for s in range(5)])
    res["test_return_gap_by_seed"] = gaps.round(4).tolist()
    res["test_return_gap_mean_and_seed_standard_error"] = [
        round(gaps.mean(), 4), round(gaps.std(ddof=1) / np.sqrt(5), 4)]
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
