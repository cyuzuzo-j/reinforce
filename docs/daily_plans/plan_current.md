# Daily Feature Plan — 2026-12-19

## Historical context (what is NOT being repeated)
Registered features to date: `log_return_momentum` (k=5, raw log-price),
`sma_close` (10), `rsi` (14), `macd` (12/26/9), `bollinger_bands` (20, 2σ),
`atr` (14). Every one of them operates in **raw price space** and none is
volatility-normalised against its own causal history. No `experiment/*`
branches exist yet. Observed defect: `macd` and `bollinger_bands` emit columns
(`macd_line`, `bb_upper_norm`, ...) whose names differ from the feature name,
so `spaces._extra_features_block` rejects them — they were never trainable.

## Proposed features

### 1. `logit_trend_z` — volatility-normalised log-odds momentum
Let `p_t ∈ (ε, 1-ε)` be the bar close and `L_t = ln(p_t / (1 - p_t))`.

    ΔL_t       = L_t − L_{t−1}
    M_t        = L_t − L_{t−k}                       (k = 6)
    σ_t        = rolling_std(ΔL, window=W)_t          (W = 24, min_periods = 4)
    feature_t  = clip( M_t / (σ_t · √k + 1e-6), −5, 5 )

### 2. `volume_surprise_z` — causal volume anomaly
    v_t        = ln(1 + volume_usd_t)
    μ_t, s_t   = rolling_mean / rolling_std of v over W=48 bars, **shifted by 1**
                 (bar t is compared to a baseline that excludes itself)
    feature_t  = clip( (v_t − μ_t) / (s_t + 1e-6), −5, 5 )

Imputation: warm-up NaNs → forward-fill → 0.0 (0 = "no information" for a
z-score). No global `.mean()/.std()` anywhere; only rolling windows.

## Theoretical edge (alpha)
* Prediction-market prices are bounded probabilities. A 2¢ move at p=0.50 and
  at p=0.97 carry very different information; log-odds is the natural
  additive (Bayesian-update) space where news arrives as roughly
  homoskedastic increments. Raw log-price momentum under-weights moves near
  p→1 and over-weights moves near p→0.
* Normalising by causal local volatility turns momentum into a
  signal-to-noise ratio, comparable across markets with very different
  liquidity — the agent is trained across many markets, so cross-sectional
  comparability matters more than in a single-asset setting.
* Volume surprise separates information-driven repricing (high relative
  volume) from thin-book drift; the policy can learn the interaction.

## Validation strategy
1. **Prefix invariance (look-ahead proof):** feature values at bar t computed
   from `history[:t]` must equal those computed from the full history.
2. **Future-perturbation test:** replace every bar after t with random noise;
   feature values ≤ t must be bit-identical.
3. **Power check:** a deliberately leaky variant (`close.shift(-1)`) must
   *fail* the same test, proving the test can detect leakage.
4. **Shifted-target test:** corr(feature_t, r_{t+1}) is computed on data whose
   future returns are pure noise independent of the past → must be ≈ 0.
5. **Chronological split:** markets ordered by `end_date`; latest 20% held out
   (`training.splits.chronological_split`); no shuffling across time.
6. **Bounded A/B training:** PPO via `scripts/train.py`, baseline (no extras)
   vs. `--extra-features logit_trend_z volume_surprise_z`, same seed and
   budget; deterministic backtest on held-out markets reporting mean episode
   return and per-step Sharpe.
