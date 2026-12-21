"""Spearman IC of probability-space features vs forward log-odds change, train vs eval.

Usage: python scripts/feature_ic_report_20261128.py data
"""
import sys

import numpy as np
import pandas as pd

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars
from polymarket_gym.features import get
from polymarket_gym.features.probability_space import LogitMomentumZ, SignedFlowZ
from polymarket_gym.training.splits import chronological_split

loader = MarketLoader(f"{sys.argv[1]}/markets.parquet", f"{sys.argv[1]}/quant_sample.parquet")
cfg = EnvConfig()
tr, ev = chronological_split(loader, cfg)
lm, sf, mom = LogitMomentumZ(), SignedFlowZ(), get("log_return_momentum")
H = 4  # forward horizon in bars
def frame(mid):
    meta = loader.load_meta(mid)
    b = build_bars(loader.load_trades(mid), cfg.bar_size, meta["end_date"])
    p = b["close"].clip(1e-4, 1 - 1e-4); lg = np.log(p / (1 - p))
    out = pd.DataFrame({"lm": lm.compute(b), "sf": sf.compute(b),
        "mom": mom.apply(b.copy(), b)["log_return_momentum"],
        "fwd": lg.shift(-H) - lg})
    return out.dropna()
def report(ids, tag):
    df = pd.concat([frame(m) for m in ids])
    ic = {c: df[c].rank().corr(df["fwd"].rank()) for c in ["lm", "sf", "mom"]}
    cc = df[["lm", "sf", "mom"]].corr()
    print(f"{tag}: n={len(df)} IC(H={H}) " + " ".join(f"{k}={v:+.4f}" for k, v in ic.items()))
    print(f"{tag}: corr lm~sf={cc.loc['lm','sf']:+.3f} lm~mom={cc.loc['lm','mom']:+.3f} sf~mom={cc.loc['sf','mom']:+.3f}")
    print(f"{tag}: |lm|==5 frac={np.mean(np.abs(df.lm)>=5):.4f} |sf|==5 frac={np.mean(np.abs(df.sf)>=5):.4f}")
report(tr, "train"); report(ev, "eval")
