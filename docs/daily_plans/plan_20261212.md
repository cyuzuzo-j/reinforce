# Daily Feature Plan — 2026-12-12

## 0. Historical context (STATE 1 findings)

Registered features on `main` (all price-only, all single-series technicals):

| name | technique | hyper-params |
|---|---|---|
| `log_return_momentum` | rolling Σ log-return | lookback=5 |
| `rsi` | Wilder-style RSI (SMA variant) | window=14 |
| `sma_close` | SMA of close | window=10 |
| `macd` | EMA(12) − EMA(26), signal EMA(9), / close | 12/26/9 |
| `bollinger_bands` | SMA ± 2σ, / close | 20, 2.0 |
| `atr` | true-range SMA, / close | 14 |

Gaps: (a) **no feature consumes volume** even though `volume_usd` is in every bar;
(b) every feature works in raw price / log-price space, which is ill-suited to a
bounded probability (a 1¢ move at p=0.02 is a 50 % log-return but nearly
noise in information terms, while at p=0.50 it is 2 %). Nothing below duplicates
any technique/hyper-parameter above.

Housekeeping found: `tests/test_features.py::_fresh_registry` resets a module
flag on the wrong object (`features._discovered` instead of
`registry._discovered`), so 4 existing feature tests fail on `main`. Fixed as a
prerequisite to make validation meaningful.

## 1. Proposed features

Notation: bar `t`, close `p_t ∈ (0,1)`, USD volume `V_t ≥ 0`,
logit `ℓ_t = ln(p_t / (1 − p_t))`, logit return `r_t = ℓ_t − ℓ_{t−1}`.

### 1a. `logit_vw_momentum` — volume-weighted logit-momentum signal-to-noise

```
M_t   = Σ_{i=t−W+1..t} r_i · V_i  /  (Σ_{i=t−W+1..t} V_i + ε)      W = 12
σ_t   = std(r_{t−S+1..t})                                          S = 48 (rolling, min_periods=W)
F_t   = clip( M_t / (σ_t + ε), −5, 5 )
```

### 1b. `amihud_illiq_z` — causal z-score of Amihud illiquidity in logit space

```
A_t   = mean_{i=t−W+1..t} |r_i| / (V_i + 1)                         W = 24
L_t   = ln(1 + 1e4 · A_t)
Z_t   = clip( (L_t − μ^{exp}_{t−1}) / (σ^{exp}_{t−1} + ε), −5, 5 )
μ^{exp}_{t−1}, σ^{exp}_{t−1} = expanding(min_periods=W) mean / std of L, shifted by 1
```

No global `.mean()` / `.std()` is used anywhere: only `.rolling()` and
`.expanding()` with an explicit one-bar shift for the normaliser.

## 2. Theoretical edge (alpha)

* **Logit space** makes returns comparable across the probability range and
  is the natural parameter of a Bernoulli outcome; it de-emphasises
  microstructure noise near the 0/1 boundaries where `log_return` explodes.
* **Volume weighting** separates *informed* repricing (moves on heavy flow,
  e.g. news) from *drift on thin books* (moves on a handful of trades).
  Prediction-market literature finds that price moves on high volume persist,
  while low-volume moves partially revert — the agent can learn to follow the
  former and fade/ignore the latter.
* **Illiquidity regime** (Amihud): when price impact per dollar is high, the
  agent's own 10 bps fee is a small fraction of the slippage risk and
  momentum signals are noisier. A regime flag lets the policy condition its
  aggressiveness. Expanding z-score keeps the feature stationary-ish within
  a market without peeking ahead.

## 3. Validation strategy

1. **Unit — causality / leakage (shift test):** for random cut points `t`,
   compute features on `history[:t+1]` and on the full history; assert equal
   at every row ≤ t. Then build a forward-shifted target
   `y_t = r_{t+1}` and *corrupt every bar after t* (shuffle future closes and
   volumes); assert all features ≤ t are bit-identical — so no information
   about `y` can flow into `F_{≤t}`.
2. **Unit — invariants:** ≥2 `assert`s inside every `apply`: no NaN/inf,
   row count unchanged, values inside the clip bounds.
3. **Integration:** `gymnasium.utils.env_checker.check_env` on an env with the
   new features; observation width grows by exactly 2.
4. **Bounded training (chronological):** `scripts/train.py` uses
   `chronological_split` (markets sorted by `end_date`, most recent 20 % held
   out; no shuffling across time). Two runs with identical seed/budget:
   baseline (no extras) vs `--extra-features logit_vw_momentum amihud_illiq_z`.
   Compare held-out eval mean reward, per-episode return and an
   episode-level Sharpe (mean / std of episode PnL across eval episodes).
5. **Data caveat:** the sandbox network policy blocks HuggingFace, so the real
   Polymarket sample cannot be built today. A synthetic, schema-compatible
   sample (`scripts/make_synthetic_sample.py`) is used to exercise the real
   PPO pipeline end-to-end. Metrics on it measure *plumbing and learnability*,
   not market alpha.
