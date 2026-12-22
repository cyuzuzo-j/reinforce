# Daily Feature Plan: 2026-12-22, `implied_resolution_clock`

## 0. Historical context (what is NOT being repeated)

- The registry holds about 32 features. Most are directional: logit momentum, signed
  flow and VWAP gaps, with several near-duplicates. Yesterday's `range_noise_ratio`
  is a non-directional volatility ratio.
- No feature uses the property that separates a binary contract from an equity:
  **the total variance left is fixed by the price itself.**
- Every past evaluation hit the same two limits: real data is blocked
  (`huggingface.co` returns 403, re-checked today), and PPO collapses to a flat policy.
- **Pilot, baseline only, 1 seed, 30k steps:** `--initial-cash 1` instead of 1000
  raised the critic's explained variance from 0.03 to 0.76. All of today's arms use it.
  It is an existing CLI flag, so no core code changes.

## 1. Mathematical definition

If the price p is a martingale that settles at Y in {0, 1}, then for any path

    E_t[ sum of all future (dp)^2 ] = Var_t(Y) = p_t (1 - p_t)

So the current price fixes the remaining quadratic variation. Dividing it by the
recent rate of variation gives an implied number of bars until resolution.

    d_t   = p_t - p_{t-1}
    raw_t = rollmean_W(d_t^2)
    qv_t  = raw_t + 2 * rollmean_W(d_t * d_{t-1})        (bid-ask bounce correction)
    qv_t  = max(qv_t, 0.1 * raw_t, tick^2 / W)           (positivity floor)
    N_t   = p_t (1 - p_t) / qv_t                         (implied bars to resolution)
    out_t = clip( ln(N_t / W) / 2, -5, 5 )

W = 32, min_periods = 8, tick = 0.001, p clipped to [tick, 1 - tick]. All of these are
fixed before looking at results. W equals the env lookback.

- Bounce correction: with observed price p + e, Var(d) is inflated by 2*Var(e) and the
  lag-1 autocovariance is -Var(e), so the two terms cancel (Roll 1984, Zhou 1996).
  Earlier evaluations repeatedly named the bounce as the main artefact.
- Imputation: closes are forward-filled; warm-up bars are set to 0. An idle window is
  not missing data. It hits the tick floor and correctly reads "far from resolution".

## 2. Theoretical edge

- It is a **risk clock, not a direction signal**. Low values mean uncertainty is
  being resolved quickly, so holding a position carries near-term settlement-type risk.
- It is symmetric between YES and NO, which `range_noise_ratio` is not.
- It is computed from observed prices only. The env's `time_to_resolution_frac` counts
  bars up to the *last trade*, which is not known live, so a causal clock is useful.
- **Expected directional IC is zero.** A large one would indicate a bug or an artefact.

## 3. Validation strategy

1. **Unit and leakage tests:** prefix invariance, future shock, forward-shifted
   target, YES/NO symmetry, recovery of a known N, bounce correction, idle and warm-up
   imputation, Gymnasium `check_env` / `reset` / `step`.
2. **Chronological split** by `end_date`, last 20 % held out, no shuffling.
3. **Offline gate, on two synthetic datasets:**
   - `null`: a new generator whose price is an *exact* martingale in probability.
   - `trend`: the existing `make_synthetic_sample.py`, which drifts to the outcome.
   - Targets: forward realised variance over 8 bars, actual bars remaining, next-bar
     return (expected 0).
   - Partial rank IC controlling for p(1-p), `hl_range`, `rv` and
     `range_noise_ratio`, with a bootstrap over markets.
   - **Gate:** the partial IC with forward variance excludes 0 on held-out markets of
     both datasets, with the same sign as in training.
   - Ablation: the same feature without the bounce correction.
4. **RL A/B** with `scripts/train.py`: baseline vs. treatment, same seeds, same steps.
   Report the paired per-market difference with a bootstrap interval, next to the flat
   and buy-and-hold benchmarks.
5. At most 3 debugging attempts, logged in a text file.
