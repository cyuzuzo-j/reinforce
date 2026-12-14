# EVALUATION — `experiment/feature-eng-20261214`

**Verdict from the adversarial reviewer: DO NOT MERGE the features into the
default observation set yet.** The leakage-test harness, the registry test fix
and the synthetic-data builder can be merged. The features themselves have no
evidence of alpha on real data, are highly collinear with existing columns,
and the RL A/B result is statistically indistinguishable from noise.

---

## 1. Context & overview

Every feature already in `polymarket_gym/features/` (SMA-10, log-return
momentum-5, RSI-14, MACD 12/26/9, Bollinger 20/2σ, ATR-14) is an equity
indicator computed in **price** space. Prices on Polymarket are probabilities
in `[0, 1]`. Today's change adds two features computed in **log-odds** space
(`polymarket_gym/features/logit_flow.py`). Both register through the existing
`@register` decorator and subclass `FeatureTransform`.

With `L_t = logit(clip(p_t, 1e-4, 1-1e-4))` and `r_t = L_t − L_{t−1}`:

| Feature | Formula | Defaults |
|---|---|---|
| `logit_return_z` | `clip(r_t / σ_w(r)_t, −5, 5)` | w=24, min_periods=6 |
| `logit_flow_imbalance` | `clip(√k · Σ ω r / Σ ω / σ_w(r)_t, −5, 5)`, with `ω = log1p(volume_usd)` | k=12, w=24 |

* **Causality:** every statistic is a trailing `.rolling(...)`. There is no
  global `.mean()` or `.std()`.
* **Imputation:** ±inf becomes NaN, values are clipped to ±5, then
  forward-filled, then zero-filled. A flat market (σ=0) or a zero-volume
  window carries the last valid signal forward; warm-up rows get 0, meaning
  "no signal".
* **Assertions:** there are 2 in each feature's `compute()` (no NaN, length
  preserved) and 2 in the shared `_write_column` (shape, finite).

### Supporting changes
* `tests/test_logit_flow.py` (12 tests):
  * prefix invariance (the value at t on `history[:t+1]` equals the value at
    t on the full history);
  * a future-perturbation test;
  * a **shifted-target leakage test**: `corr(f_t, r_{t+1})` stays below 0.08,
    and a deliberately leaky control must exceed 0.2, which proves the test
    can detect a leak;
  * flat and boundary markets;
  * Gymnasium `check_env` with both features in the observation space.
* `tests/test_features.py`: fixed the pre-existing `_fresh_registry` bug. It
  reset `_discovered` on the package rather than the registry module, which
  left the registry empty. **3 tests failed on `main` before this fix.**
* `scripts/build_synthetic.py`: `huggingface.co` is blocked by this sandbox's
  network policy, so this script writes a synthetic dataset in the
  `MarketLoader` schema.
* `scripts/eval_heldout.py`: deterministic evaluation of the final models on
  every held-out market.

## 2. Metrics

**Setup.**
* Runs the real `scripts/train.py` pipeline (SB3 PPO, PyTorch CPU).
* Data: synthetic, 40 markets. `chronological_split` sorts them by
  `end_date`, giving 32 train and 8 eval markets. No shuffling.
* 60 000 timesteps, 4 envs, `n_steps=512`, seeds 0 and 1.
* Baseline uses the 7 default window columns. Treatment adds
  `logit_return_z` and `logit_flow_imbalance`.
* Debugging attempts used: **0 / 3**.

**Held-out results.** Deterministic policy, every one of the 8 eval markets.
Returns are % of initial cash. "Sharpe" is the per-episode `mean/std·√n` of
bar rewards, averaged over markets. It is not annualised.

| Run | Mean return | Mean episode Sharpe | Per-market returns (%) |
|---|---|---|---|
| baseline s0 | 5.76 % | 0.606 | 0, 46.1, 0, 0, 0, 0, 0, 0 |
| baseline s1 | 3.79 % | 0.386 | −9.0, 46.1, 44.4, −9.8, −18.0, 4.2, −27.6, 0 |
| treatment s0 | 5.56 % | 0.707 | −22.5, 101.6, 16.8, −38.2, 11.5, 0, −24.8, 0 |
| treatment s1 | 10.80 % | 0.542 | −39.4, 118.5, 54.3, −18.3, 35.3, −23.3, −31.6, −9.0 |
| **baseline (avg)** | **4.78 %** | **0.50** | |
| **treatment (avg)** | **8.18 %** | **0.62** | |

**Paired difference** (treatment − baseline, per market, seed-averaged):
+3.4 pp, with a standard error of **11.1 pp** (t ≈ 0.31, n = 8). This is **not
significant.**

**EvalCallback curves** (mean of 3 episodes at 10k…60k steps):
* Treatment swings between −300 and +685 between checkpoints.
* Baseline s0 sits at 0 (never trades) until 50k steps.

Neither arm has converged.

**Feature diagnostics.** Spearman correlations across 5 760 synthetic bars:

| | `log_return` (existing) | `rsi` | `log_return_momentum` | next-bar logit return |
|---|---|---|---|---|
| `logit_return_z` | **0.91** | 0.54 | 0.59 | 0.30 |
| `logit_flow_imbalance` | 0.50 | **0.92** | 0.78 | 0.42 |

* `logit_flow_imbalance` hits the ±5 clip on **8.1 %** of bars.
* `logit_return_z` hits it on 0.02 % of bars.

## 3. Adversarial pleading (Reversing Chain-of-Thought)

*Persona: a senior quant reviewing a junior's PR, looking for reasons to
reject it.*

**Work backwards from a catastrophic loss.** Assume this branch is merged and
the agent loses money on live markets. Each scenario below is a market regime
that would cause it, and the mechanism in these features that makes it happen.

1. **Resolution-cliff whipsaw.** Logit is designed to amplify moves near 0
   and 1, so 0.97 → 0.98 counts as ≈10× a mid-range move.
   * Real Polymarket books near the boundaries are thin. A single $50 clip
     can move the price 0.98 → 0.95 and back.
   * `logit_return_z` reports that as a 4–5σ event. With σ measured over
     only 24 bars, it reports it again when the price reverts.
   * Result: the policy buys exactly the noise tick that the logit transform
     inflated, then pays the 10 bps fee twice on the round trip.
   * In short, the stated alpha ("boundary moves carry more information")
     becomes a loss mechanism ("boundary moves carry more *noise*") whenever
     microstructure dominates. The synthetic data has no microstructure, so
     today's test cannot tell these two cases apart.
2. **Synthetic-data circularity.** The generator has a deterministic
   `t³` drift toward the outcome. *Every* momentum feature predicts the next
   bar on this data: ρ = 0.30–0.42, including the *existing* RSI and
   momentum features.
   * The +3.4 pp treatment edge, even if it were significant, is measured on
     a world built so that trend-following wins.
   * Real markets also contain mean-reverting rumour spikes, e.g. a "Breaking:
     candidate X drops out" story that is retracted 2 hours later.
   * A momentum-in-σ-units feature buys the top of those spikes.
3. **Collinearity and the curse of dimensionality.**
   * `logit_return_z` is a rank-preserving rescale of the existing
     `log_return` column (ρ = 0.91) and adds little information.
   * `logit_flow_imbalance` is almost a duplicate of RSI (ρ = 0.92).
   * The Conv1d extractor now gets 9 input channels instead of 7, while
     training data is 32 markets × ~140 bars.
   * The widening gap between the two treatment seeds (5.6 % vs 10.8 %, with
     the EvalCallback swinging ±600) is what over-parameterised variance
     looks like, not signal.
4. **Clip saturation destroys information.** F hits ±5 on 8 % of bars.
   * The `√k` scaling assumes i.i.d. returns. In trending regimes the
     returns are autocorrelated, so the statistic is mis-scaled
     *systematically*, not just occasionally.
   * A saturated feature is a binary flag, and its meaning changes with the
     regime. That is a non-stationarity trap.
5. **σ estimator non-stationarity.** The 24-bar σ falls toward ε as a market
   settles into a near-certain state with flat ticks.
   * The first real tick after a quiet stretch then produces a huge z-score,
     right at the time the agent should be flat.
   * Forward-filling through σ = 0 holds a stale signal through a quiet
     stretch, which may be days of real time.
6. **Volume weighting is not order-flow imbalance.** `volume_usd` is
   unsigned, so ω only reweights the logit returns. It does not measure
   aggressor side.
   * The name `logit_flow_imbalance` oversells what the feature does.
   * Wash trading and liquidity-mining volume on Polymarket would add
     weight to manipulated bars.
7. **Statistical power.** n = 8 held-out markets × 2 seeds gives t ≈ 0.31 on
   the paired difference.
   * Market 2 (+101 / +118 %) accounts for most of the treatment's edge.
   * With that one market removed, the treatment *underperforms* baseline in
     5 of the remaining 7 markets.
8. **Compute cost.** Each `step()` recomputes both features from the full
   `history_df` in pandas.
   * Throughput fell from ~30 to ~20 fps, about −33 %.
   * At 2M timesteps that is several extra GPU-hours per experiment for a
     null result.

**Argument against merging.** Today's evidence shows:
* the features are causal and correct;
* they are mostly redundant with existing columns;
* their claimed alpha is untested on real microstructure;
* their measured effect on the A/B is noise.

Merging them as defaults would add dimensionality and slow the env for zero
demonstrated benefit. Keep them registered but opt-in (they already are, via
`extra_features`).

## 4. Next steps (prescribed by today's telemetry)

1. **Unblock real data first.** Allow `huggingface.co` in the environment's
   network policy, or pre-stage `data/` in the container. Without real data,
   no feature verdict means anything. Rerun this exact A/B on real data
   before trying anything new.
2. **Decorrelate instead of adding columns.**
   * Replace `logit_return_z` with the *residual* of `logit_return_z`
     regressed on `log_return`, using a rolling 24-bar OLS that stays
     causal. Use that residual only if its |ρ| with `log_return` is < 0.5.
   * Drop either `logit_flow_imbalance` or `rsi`. Never use both.
3. **Fix saturation.** Remove `√k`, or estimate σ of the k-bar drift directly
   with `D.rolling(w).std()`. Target a clip rate of < 1 %.
4. **Add a microstructure guard.** Gate logit features on a minimum trailing
   `n_trades`, e.g. ≥ 3 in the bar. Below that, emit 0.
5. **Improve statistical power.** Use ≥ 5 seeds, ≥ 40 held-out markets and a
   paired bootstrap CI on the per-market difference. Report the result with
   the single best market removed.
6. **Make features incremental.** Cache the rolling state per episode in
   `pack_observation`, so it does not recompute O(T) per step. This recovers
   the 33 % fps loss.
7. **Fix the latent bug.** `macd` and `bollinger_bands` emit columns whose
   names differ from their registry names, so `extra_features=("macd",)`
   raises. Make them one-column-per-registry-name, or teach
   `_extra_features_block` about multi-column features.
8. **Clean up existing lint debt.** `ruff` reports 6 errors in
   `features/__init__.py`, `registry.py`, `rsi.py`, `trend.py` and
   `volatility.py`, plus 17 in `tests/`. All of them are pre-existing; the
   files touched today lint clean.
