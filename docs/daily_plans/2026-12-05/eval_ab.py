"""Deterministic OOS evaluation over every eval market + offline IC of the feature."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from stable_baselines3 import PPO
import polymarket_gym  # noqa
from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader, build_bars
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.feed import HistoricalFeed
from polymarket_gym.training.splits import chronological_split
from polymarket_gym.features import get

S = Path(sys.argv[1]); out = {}

def episode(model, env, mid):
    obs, _ = env.reset(seed=0, options={"market_id": mid})
    pv = [env.cfg.initial_cash]; done = False; trades = 0; last = None
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(int(a))
        pv.append(info["pv"]); done = term or trunc
        if last is not None and int(a) != last: trades += 1
        last = int(a)
    pv = np.array(pv); ret = np.diff(pv) / pv[:-1]
    sharpe = ret.mean() / ret.std() * np.sqrt(len(ret)) if ret.std() > 0 else 0.0
    return pv[-1] / pv[0] - 1.0, sharpe, trades

def ic(data):
    l = MarketLoader(f"data/{data}/markets.parquet", f"data/{data}/quant_sample.parquet")
    tr, ev = chronological_split(l, EnvConfig()); f = get("logit_vwap_expz"); res = {}
    for name, ids in (("train", tr), ("eval", ev)):
        zs, ys = [], []
        for mid in ids:
            b = build_bars(l.load_trades(mid), "1h", l.load_meta(mid)["end_date"])
            L = np.log(b["close"] / (1 - b["close"]))
            y = L.shift(-1) - L  # forward-shifted target
            zs.append(f.compute(b)); ys.append(y)
        z = pd.concat(zs, ignore_index=True); y = pd.concat(ys, ignore_index=True)
        m = y.notna()
        res[name] = float(np.corrcoef(z[m], y[m])[0, 1])
        res[name + "_placebo_lag"] = float(np.corrcoef(z[m].shift(1).fillna(0), y[m])[0, 1])
    return l, ev, res

for data in ("edge", "null"):
    l, ev, res = ic(data); out[f"ic_{data}"] = res
    for arm, feats in (("base", ()), ("feat", ("logit_vwap_expz",))):
        for s in (0, 1):
            run = S / "runs" / f"{data}_{arm}_s{s}"
            if not (run / "final_model.zip").exists(): continue
            cfg = EnvConfig(seed=s, extra_features=feats)
            env = PolymarketDirectionalEnv(config=cfg, feed=HistoricalFeed(l, cfg))
            model = PPO.load(run / "final_model.zip", device="cpu")
            rs = [episode(model, env, m) for m in ev]
            out[f"{data}_{arm}_s{s}"] = {
                "mean_return": float(np.mean([r[0] for r in rs])),
                "mean_sharpe": float(np.mean([r[1] for r in rs])),
                "mean_switches": float(np.mean([r[2] for r in rs])),
                "per_market_return": [round(r[0], 4) for r in rs]}
print(json.dumps(out, indent=1))
