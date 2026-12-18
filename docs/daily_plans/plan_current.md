# Daily Feature Plan — 2026-12-18

## Prior art (from git history)
Registered features: `sma_close` (10), `log_return_momentum` (5), `rsi` (14),
`macd` (12/26/9), `bollinger_bands` (20, 2σ), `atr` (14). All operate in
**price space**. No previous `experiment/feature-eng-*` branches exist, so no
prior telemetry is available to prune against. Today's feature is
deliberately non-duplicative: a new transform space (logit) and a new
normaliser (causal rolling volatility), not a re-tune of the above.

## Proposed feature: `logit_momentum_z`

Let `p_t ∈ (0,1)` be the YES close price at bar t.

1. Clip: `p̃_t = clip(p_t, ε, 1-ε)`, ε = 0.01.
2. Log-odds: `ℓ_t = ln(p̃_t / (1 - p̃_t))`.
3. Logit increments: `Δℓ_t = ℓ_t − ℓ_{t−1}`  (Δℓ_0 := 0).
4. k-bar logit momentum: `M_t = Σ_{i=0}^{k−1} Δℓ_{t−i}`, k = 8.
5. Causal volatility: `σ_t = std(Δℓ_{t−W+1..t})`, rolling W = 48, min_periods = 8.
6. Z-score: `z_t = M_t / (σ_t·√k + δ)`, δ = 1e-6, then `clip(z_t, −5, 5)`.
7. Imputation: `σ_t` NaN during warm-up → forward-fill, then z NaN → 0
   (neutral, "no evidence of trend").

All statistics are trailing (`rolling`) — no global `.mean()/.std()`.

## Theoretical edge (alpha)
* A 1¢ move at p=0.50 and at p=0.97 are not equivalent information events:
  in log-odds space the latter is ~8× larger. Price-space momentum (existing
  `log_return_momentum`) under-weights moves near 0/1 and over-weights noise
  near 0.5. Logit space linearises belief updates (Bayesian evidence is
  additive in log-odds).
* Prediction markets show documented **under-reaction / drift** after news
  (information diffuses across thin order books). A volatility-normalised
  momentum estimate (t-stat-like) separates a real drift from a noisy
  regime, which raw momentum cannot.
* Normalising by causal σ makes the feature scale-free across markets with
  very different liquidity, which matters because the env samples random
  markets per episode.

## Validation strategy
1. **Causality / leakage proofs (unit tests)**
   * Prefix invariance: feature computed on `history[:t]` equals the feature
     at t computed on full history, for every t.
   * Future perturbation ("shifted target"): replace all bars after t with
     the target series shifted forward / random noise; feature values ≤ t
     must be bit-identical.
2. **Programmatic asserts** inside the transform: no NaN/inf, row count
   preserved, |z| ≤ 5.
3. **Chronological split**: `training.splits.chronological_split` — markets
   sorted by `end_date`, last 20% held out; no shuffling across time.
4. **Bounded training**: `scripts/train.py` (SB3 PPO / PyTorch) baseline vs.
   `--extra-features logit_momentum_z`, identical seeds and budget; compare
   eval mean reward and per-episode Sharpe of eval rewards.
