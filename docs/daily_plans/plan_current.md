# Daily Feature Plan — 2026-12-17

## Historical context
Registered features before today (all price-only, raw/price-normalized, no volume, no causal scaling):
`log_return_momentum` (k=5), `rsi` (14), `sma_close` (10), `macd` (12/26/9, /close),
`bollinger_bands` (20, 2σ, /close), `atr` (14, /close).
Not yet explored: (a) **logit-space** transforms (natural for bounded [0,1] probability prices),
(b) **volume / VWAP** information, (c) **expanding-window (causal) z-scoring** of features.
Today's features combine all three; no technique or hyperparameter duplicates prior work.

## Proposed features (module `polymarket_gym/features/logit_flow.py`)

Notation: `p_t` = bar close clipped to `[ε, 1-ε]`, `ℓ_t = logit(p_t) = ln(p_t / (1-p_t))`,
`U_t` = bar USD volume, `Q_t` = bar token volume. `Z^exp_t(x)` = causal expanding z-score:

    Z^exp_t(x) = clip( (x_t − mean(x_{0..t})) / std(x_{0..t}), −5, 5 ),  min_periods = 8

(implemented with `.expanding(min_periods=8)`; std < 1e-9 → 0).

1. **`logit_vwap_gap`** (w = 24 bars):

       VWAP_t = Σ_{i=t-w+1..t} U_i / Σ_{i=t-w+1..t} Q_i        (rolling, min_periods=1)
       gap_t  = ℓ_t − logit(VWAP_t)
       feature = Z^exp_t(gap)

2. **`volume_confirmed_logit_mom`** (k = 6, w = 24):

       Δℓ_t   = ℓ_t − ℓ_{t-k}
       RV_t   = ln(1 + U_t / mean(U_{t-w+1..t}))                 (relative volume)
       feature = Z^exp_t(Δℓ_t · RV_t)

## Theoretical edge (alpha)
* Probability prices are bounded; a 1¢ move at p=0.50 and at p=0.97 carry very different
  information. Logit removes the boundary compression, making momentum comparable across
  price levels (existing `log_return_momentum` is asymmetric near 0/1).
* VWAP is where the money actually traded. Close far above VWAP on thin volume suggests a
  fragile mark (mean-reversion candidate); close near VWAP suggests consensus.
* Moves on abnormally high volume are more likely informed (Kyle-style informed flow) and
  should persist; moves on low volume are noise. The product encodes that interaction.
* Expanding z-score makes the scale stationary *within* an episode without using future data.

## Time-series validation strategy
1. **Prefix-invariance test** (look-ahead proof): feature value at bar t computed on
   `history[:t+1]` must equal the value at t computed on the full history, and must be
   unchanged when every bar after t is replaced by adversarial garbage.
2. **Shifted-target test**: on a pure random walk (no edge by construction),
   `corr(feature_t, ret_{t+1})` must be ≈ 0 (|ρ| < 0.05, n=20k), whereas a deliberately
   leaky control (feature built from `ret_{t+1}`) must show |ρ| > 0.5 — proving the test
   has power.
3. **Chronological market split**: `chronological_split` (eval = latest 20% by end_date);
   no shuffling. PPO baseline (7 base window features) vs. baseline + 2 new features, same
   seeds, same timesteps; report held-out mean episode return and per-step Sharpe.

## Data caveat
The HF Polymarket dataset is unreachable from this environment (proxy 403). Validation
training runs on a synthetic Polymarket-schema dataset (`scripts/make_synthetic_data.py`):
logit-space Brownian bridges converging to the resolved outcome. Results are a pipeline
smoke test, **not** evidence of alpha.
