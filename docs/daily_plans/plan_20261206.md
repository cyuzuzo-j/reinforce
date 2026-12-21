# Daily Plan — 2026-12-06: Logit-Space Momentum & Amihud Illiquidity

## Historical context (STATE 1 findings)
Registered features to date (all price-space technicals, no prior `experiment/*` branches):
`log_return_momentum(5)`, `sma_close(10)`, `rsi(14)`, `macd(12/26/9)`,
`bollinger_bands(20, 2.0)`, `atr(14)`. None of them (a) respect the bounded [0,1]
geometry of prediction-market prices, (b) use volume, or (c) are scale-normalised
with a causal expanding statistic. Today's work fills those three gaps without
re-using any prior technique/hyperparameter.

## Feature 1 — `logit_momentum_z`
Let `p_t = clip(close_t, ε, 1-ε)`, `ε = 1e-4`, `ℓ_t = ln(p_t / (1-p_t))`, `r_t = ℓ_t - ℓ_{t-1}`.

    M_t   = Σ_{i=0}^{L-1} r_{t-i}                       (L = 12, rolling)
    σ_t   = sqrt( expanding_mean_{s≤t}( r_s² ) )        (min_periods = 24)
    F1_t  = clip( M_t / (σ_t · sqrt(L) + δ), -5, 5 )    (δ = 1e-8)

**Alpha.** Price-space returns are mechanically compressed near 0/1 (a 1¢ move at
p=0.98 is information-dense; at p=0.5 it is noise). The logit map is the
natural parameter of a Bernoulli belief, so logit increments approximate Bayesian
evidence updates. Normalising by the *causal* realised logit volatility gives a
t-statistic-like "evidence drift" comparable across markets: persistent
informed flow (slow information diffusion) should show up as |F1| ≫ 1.

## Feature 2 — `amihud_illiquidity_z`
    A_t   = |r_t| / (volume_usd_t + 1)                  (per-bar Amihud ratio, logit space)
    Ā_t   = rolling_mean_{W}(A_t)                       (W = 24)
    F2_t  = clip( (ln(1+Ā_t·1e3) - μ^exp_t) / (s^exp_t + δ), -5, 5 )
    μ^exp_t, s^exp_t = expanding mean / std of ln(1+Ā·1e3), min_periods = 24

**Alpha.** Price impact per dollar. High illiquidity ⇒ moves are cheap to cause and
more likely to mean-revert (noise traders), low illiquidity with drift ⇒ informed
consensus. Gives the agent a regime conditioner for F1 (interaction learned by MLP).

## Look-ahead discipline
* Only `.rolling()` / `.expanding()` operations over `history_df` (bars observed so far).
* No global `.mean()/.std()`.
* NaN policy: warm-up NaNs → `ffill` (carry last causal value) → `fillna(0)` (neutral).

## Validation strategy
1. **Unit (leakage)**: (a) prefix-invariance — feature computed on `history[:k]`
   equals feature on full history at index `k-1` for all k; (b) future-perturbation —
   randomly corrupting bars `> t` leaves values `≤ t` bit-identical; (c) shifted-target
   test — feature correlation with the *future* return computed on a pure random walk
   is statistically indistinguishable from zero, while a deliberately leaky control
   (`shift(-1)`) is detected.
2. **Class asserts**: no NaN/inf, output length == window length, bounded in [-5, 5].
3. **Env integration**: `check_env` on enriched observation space.
4. **Training**: `scripts/train.py` PPO, chronological market split (by `end_date`,
   last 20% held out, no shuffling across time). A/B: baseline vs. `+logit_momentum_z
   +amihud_illiquidity_z`, same seed & budget, compare eval mean reward.
