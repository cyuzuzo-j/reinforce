# Daily Feature Plan — 2026-12-15

## Historical context (do not duplicate)
Already in `polymarket_gym/features/`: `sma_close` (w=10), `log_return_momentum` (w=5),
`rsi` (w=14), `macd` (12/26/9), `bollinger_bands` (w=20, k=2), `atr` (w=14).
All operate in **raw price space**. Defect found: `macd`, `bollinger_bands`, `atr`
register names that differ from the columns they emit, so `spaces._extra_features_block`
raises `missing columns` if they are listed in `EnvConfig.extra_features`.

## Proposed features (new technique: log-odds space)
Polymarket closes are probabilities `p_t ∈ (0,1)`. Price-space indicators are
heteroscedastic by construction (a 1c move at p=0.50 ≠ 1c at p=0.97). Map to log-odds:

    L_t = log(p̃_t / (1 − p̃_t)),   p̃_t = clip(p_t, ε, 1 − ε),  ε = 1e-3

### 1. `logit_momentum_z` (n = 8, min_periods = 8, clip = ±5)
    ΔL_t   = L_t − L_{t−1}
    σ_t    = sqrt( expanding_mean_{s≤t}(ΔL_s²) )          # causal, expanding RMS
    Z_t    = clip( (L_t − L_{t−n}) / (σ_t · sqrt(n)), −5, 5 )
A volatility-normalised t-statistic of the n-bar log-odds drift.

### 2. `logit_efficiency_ratio` (n = 16) — signed Kaufman ER in log-odds space
    ER_t = (L_t − L_{t−n}) / Σ_{i=t−n+1..t} |ΔL_i|     ∈ [−1, 1]
Zero denominator (flat market) → NaN → ffill → 0.

## Theoretical edge (alpha)
* Information arrival in prediction markets is lumpy and directional: once
  news hits, the price walks toward 0/1 in a series of *same-sign* moves
  (high |ER|), whereas noise trading produces mean-reverting chop (ER ≈ 0).
* Log-odds removes the boundary compression near 0/1, so a sustained move
  at p=0.95 registers comparably to one at p=0.5 — raw `log_return_momentum`
  cannot do that.
* Z-scaling by the market's *own* expanding vol makes the signal comparable
  across thin and liquid markets without global statistics.

## Imputation
Warm-up bars (< n or < min_periods) are NaN → `ffill()` (carry last known
value; never back-fill, which would leak) → `fillna(0.0)` (neutral = no signal).

## Validation strategy (time-series)
1. **Prefix invariance**: feature computed on `history[:t]` equals feature
   computed on full history at row t, for every t (proves no future rows used).
2. **Future-perturbation test**: randomise bars after t; features ≤ t unchanged.
3. **Shifted-target test**: on i.i.d. random-walk log-odds, |corr(feature_t, ΔL_{t+1})|
   ≈ 0 while a deliberately leaky control (feature built from `shift(-1)`) shows
   strong correlation — the test must discriminate the two.
4. Runtime asserts in every class (no NaN, length preserved, bounds).
5. Chronological market split (`chronological_split`, newest 20% = eval),
   baseline PPO vs PPO + {logit_momentum_z, logit_efficiency_ratio}, same seed
   and budget, via `scripts/train.py`. No shuffling across time.
