"""Offline regime IC for range_noise_ratio on the chronological split.

Usage: python scripts/regime_ic_20261221.py data/
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars
from polymarket_gym.features import get
from polymarket_gym.training.splits import chronological_split

d = Path(sys.argv[1])
cfg = EnvConfig()
loader = MarketLoader(d / "markets.parquet", d / "quant_sample.parquet")
tr, ev = chronological_split(loader, cfg, eval_frac=0.2)
others = ["logit_efficiency_ratio", "atr"]


def frame(ids):
    rows = []
    for mid in ids:
        meta = loader.load_meta(mid)
        b = build_bars(loader.load_trades(mid), cfg.bar_size, meta["end_date"])
        f = pd.DataFrame(index=b.index)
        f["nr"] = get("range_noise_ratio").compute(b)
        for o in others:
            out = get(o).apply(b.copy(), b)
            f[o] = out[next(c for c in out.columns if c not in b.columns)]
        f["hl_range"], f["rv"] = b["hl_range"], b["rv"]
        p = b["close"].clip(1e-4, 1 - 1e-4)
        logit = np.log(p / (1 - p))
        r = logit.diff()
        fwd = r.shift(-1)  # target shifted forward (t+1)
        f["reversal"] = -r * fwd
        f["abs_fwd"] = fwd.abs()
        rows.append(f.iloc[24:].dropna())
    return pd.concat(rows)


res = {}
for nm, ids in (("train", tr), ("eval", ev)):
    f = frame(ids)
    rk = f.rank()
    res[nm] = {"n": len(f),
        "ic_nr_vs_reversal": rk["nr"].corr(rk["reversal"]),
        "ic_nr_vs_abs_fwd": rk["nr"].corr(rk["abs_fwd"]),
        "rho_nr_vs": {c: rk["nr"].corr(rk[c]) for c in others + ["hl_range", "rv"]}}
print(json.dumps(res, indent=2, default=float))
