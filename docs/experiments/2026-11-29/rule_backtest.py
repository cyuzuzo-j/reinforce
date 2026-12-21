"""Rule policy through the real env on chronological eval markets: long iff feature > thr."""
import json, sys
import numpy as np
from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader
from polymarket_gym.env import PolymarketDirectionalEnv
from polymarket_gym.feed import HistoricalFeed
from polymarket_gym.spaces import N_WINDOW_FEATURES
from polymarket_gym.training.splits import chronological_split

def run(feat, thr, ids_kind):
    cfg = EnvConfig(extra_features=(feat,) if feat else ())
    l = MarketLoader("data/markets.parquet", "data/quant_sample.parquet")
    tr, ev = chronological_split(l, cfg)
    ids = ev if ids_kind == "eval" else tr
    env = PolymarketDirectionalEnv(config=cfg, feed=HistoricalFeed(l, cfg))
    rets, steps = [], []
    for m in ids:
        obs, _ = env.reset(seed=0, options={"market_id": m}); tot = 0.0
        for _ in range(100000):
            a = 1 if feat is None else (2 if obs["window"][-1, N_WINDOW_FEATURES] > thr else 0)
            if feat is None and obs["scalars"][0] == 0: a = 2   # buy & hold
            obs, r, te, trc, _ = env.step(a); tot += r; steps.append(r / cfg.initial_cash)
            if te or trc: break
        rets.append(tot)
    l.close(); s = np.array(steps)
    return {"feat": feat, "thr": thr, "mean_ret": float(np.mean(rets)), "hit": float(np.mean(np.array(rets) > 0)),
            "sharpe_step": float(s.mean() / s.std(ddof=1))}
out = [run(None, 0, "eval")]
for f, thrs in (("logit_velocity_z", (0.0, 1.0, 2.0)), ("log_return_momentum", (0.0, 0.05, 0.1))):
    out += [run(f, t, "eval") for t in thrs]
print(json.dumps(out, indent=1)); json.dump(out, open(sys.argv[1], "w"), indent=1)
