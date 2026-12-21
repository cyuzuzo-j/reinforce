# EVALUATION — `logit_flow_z` (2026-12-11)

Branch: `experiment/feature-eng-2026-12-11-logit-flow` · Plan: `docs/daily_plans/plan_20261211.md`

**Verdict (reviewer): DO NOT MERGE the feature into the default observation set.**
The supporting fixes (test-harness repair, synthetic builder, OOS evaluator) can be
cherry-picked on their own.

---

## 1. Context & overview

New registered transform `LogitVolumeFlowZ` (`polymarket_gym/features/logit_flow_20261211.py`, registry name `logit_flow_z`):

```
p̃_t  = clip(close_t, 1e-4, 1 − 1e-4)
ℓ_t  = ln(p̃_t / (1 − p̃_t))                        # log-odds
Δℓ_t = ℓ_t − ℓ_{t−1}            (Δℓ_0 = 0)
F_t  = Σ_{k<12} v_{t−k}·Δℓ_{t−k} / (Σ_{k<12} v_{t−k} + 1e-9)   # USD-volume-weighted log-odds drift
z_t  = clip((F_t − μ^exp_t) / σ^exp_t, −5, 5)       # expanding(min_periods=24) stats only
NaN → ffill → 0                                      # warm-up / zero-dispersion imputation
```

Hypothesis: Bayesian updates add up in log-odds, so logit increments measure
information arrival consistently across the whole probability range. Weighting by
volume separates capital-backed (informed) moves from thin-book noise prints.

Integration: the feature is opt-in via `EnvConfig.extra_features` /
`--extra-features logit_flow_z`. The observation `window` grows from `(32, 7)` to
`(32, 8)`. `check_env` passes, and `reset()`/`step()` keep `observation_space.contains(obs)`.

Guarantees, enforced by tests in `tests/test_logit_flow_20261211.py` (9 tests; full suite 55/55 passing at the time of the experiment):

* **Prefix invariance:** for every `t ∈ [0, 200)`, the feature computed on
  `history[:t+1]` equals row `t` of the full-history computation (atol 1e-12).
* **Forward-shifted target:** with `y_t = Δℓ_{t+1}`, randomising every bar after
  `t` changes `y_t` but leaves the feature at rows `≤ t` bit-identical. A
  deliberately leaky `shift(−1)` control *fails* the same check, so the test can
  detect leakage.
* `|corr(z_t, y_t)| < 4/√N` on a driftless walk, while the leaky control has corr > 0.99.
* The feature class asserts no NaN, a length-preserving output, finite values and
  the clip bound (5 runtime asserts).

Also fixed: the `_fresh_registry` helper in `tests/test_features.py` reset
`features._discovered` (a package attribute) instead of `registry._discovered`.
Because of that, **5 feature tests were failing on `main`** before this branch.

## 2. Metrics

### Data caveat (read first)
The Hugging Face dataset host is **blocked by this session's network policy** (HTTP
403 from the egress proxy), so `scripts/build_sample.py` could not run. All
training used `scripts/build_synthetic_20261211.py`: 40 markets of 144 hourly bars in
`MarketLoader` schema, with a hidden binary outcome, noise traders, and i.i.d.
"informed" hours that push log-odds toward the outcome with larger USD size.
**Nothing below is evidence about real Polymarket alpha.**

### Feature diagnostics (Spearman, `docs/daily_plans/results_20261211/diagnostics.txt`)

| feature | IC fwd1 train | IC fwd1 eval | IC fwd6 train | IC fwd6 eval |
|---|---|---|---|---|
| **logit_flow_z** | **+0.022** | **−0.038** | **+0.031** | **+0.003** |
| log_return_momentum | +0.093 | +0.066 | +0.202 | +0.177 |
| rsi | +0.145 | +0.134 | +0.338 | +0.309 |
| macd_line | +0.170 | +0.158 | +0.402 | +0.402 |

With n_eval = 912 bars, the noise band is about ±0.066, so the new feature's IC is
indistinguishable from zero and **flips sign** between train and eval. Collinearity:
ρ = 0.40 with momentum, 0.41 with RSI, 0.17 with MACD.

### Bounded PPO A/B (SB3 + PyTorch, `scripts/train.py`, 80k steps, 4 envs, n_steps 512, seeds 0/1)

Split: `chronological_split`, with the latest 20% of markets by `end_date` (8 markets) held out. No shuffling.

| arm | seed | final train `ep_rew_mean` (stochastic) | OOS mean return | OOS hit rate | OOS Sharpe (x-sec) | EvalCallback mean |
|---|---|---|---|---|---|---|
| baseline | 0 | −18.9 | 0.000 | 0/8 | 0.00 | 0.0 ×4 |
| baseline | 1 | −81.1 | 0.000 | 0/8 | 0.00 | 0.0 ×4 |
| +logit_flow_z | 0 | −7.4 | 0.000 | 0/8 | 0.00 | 0.0 ×4 |
| +logit_flow_z | 1 | −11.3 | 0.000 | 0/8 | 0.00 | 0.0 ×4 |

* **Every deterministic policy converged to "never trade."** All 32 OOS episodes
  returned exactly 0.0, so the Sharpe comparison is **undefined / null**.
* The less-negative training reward in the feature arms reflects how fast the
  *stochastic* policy stops paying fees (entropy dropped from −1.09 to −0.65 / −0.36).
  It does not show profitable trading. With n = 2 seeds, and base seed 1 being an
  outlier, this is not a statistically meaningful gain.
* Value loss went from about 1.5e4 to 1e2–9e2, and explained variance is ≤ 0.08.
  The critic barely learns, which points to rewards in raw USD (unscaled) as a
  pre-existing pipeline issue.

### Debug log (bounded 3; used 1)
1. *Logic error in the validation setup:* the first synthetic generator had informed
   drift of about 30 logit/lifetime, so prices pinned at 0.01/0.99 within hours.
   On that data, `logit_flow_z` showed ρ = −0.84 with MACD and raw-vs-z correlation
   as low as −0.37. Runs were stopped, the generator was recalibrated (noise σ
   0.03→0.01, push U(0.005,0.03)→U(0.001,0.0036)) and training was re-run.
   No PyTorch tracebacks occurred.

## 3. Adversarial pleading (Reversing Chain-of-Thought)

*Work backwards from a blown-up book to the market structure that causes it.*

**Catastrophe:** the agent goes long YES on a strongly positive `logit_flow_z` just
before the market resolves NO, and loses nearly the whole position.

1. **When is volume-weighted log-odds drift anti-informative?** When the volume is
   *uninformed but large*: retail pile-ins on news headlines, wash or incentive
   farming (Polymarket has run liquidity rewards), or one whale moving a thin book.
   Volume weighting then *amplifies* exactly the flow we wanted to discount. The
   feature has no notion of trade sign or aggressor side; it infers flow direction
   from the price change, which is circular.
2. **The logit transform magnifies tail noise.** Near 0.01/0.99, a 1-tick bounce is
   a log-odds move of about 0.1–0.7. The ε = 1e-4 clip allows |ℓ| ≈ 9.2. One
   spurious print at 0.995 in a thin book creates an enormous Δℓ, and if it carries
   size it dominates F for 12 bars. The model is most confident exactly where
   resolution risk (binary jump to 0/1) is greatest.
3. **Expanding z-scores are non-stationary by construction.** μ and σ include the
   whole market history, so a burst early in the market keeps z biased for the rest
   of the episode. Attempt 1 showed this directly: once flow stopped, the stale mean
   pinned z negative for dozens of bars. Late in a market, σ^exp is dominated by
   early regimes, so the feature becomes desensitised just when news arrives most
   often, close to resolution.
4. **Clip-and-ffill hides regime breaks.** Forward-filling the last z through
   zero-dispersion stretches tells the policy that flow is still elevated when the
   market has actually gone quiet.
5. **Dimensionality and collinearity.** The observation grows by 32 values (one
   column × lookback), and the feature is ρ ≈ 0.4 with momentum and RSI. On 32
   training markets (~3.6k bars), adding a weakly informative, sign-unstable
   regressor mostly adds variance. Its IC sign flip between train and eval is a
   textbook overfitting precursor.
6. **The evidence is empty.** The synthetic DGP *was designed* to reward volume-flow
   features, yet IC ≈ 0 and the RL result is a degenerate null. If the feature cannot
   show an edge on data built to favour it, there is no basis for believing it has
   one on real Polymarket tape.
7. **Compute cost.** The per-step pandas recomputation over the full history is
   O(T) per step, so episodes cost O(T²). The feature arms ran noticeably slower
   than baseline, which limits how much tuning is affordable.

**Conclusion:** merging this into a default feature set would add noise, collinearity
and computational cost with no demonstrated benefit. Keep it registered but opt-in
only (it already is), and do not enable it in any production config.

## 4. Next steps (from today's telemetry)

1. **Fix the learning signal before testing any more features.** Every arm collapsed
   to "flat." Scale rewards (for example log-PV change or reward/initial_cash), check
   the fee-vs-edge balance, and raise the budget (≥ 500k steps), or no feature A/B can
   be measured. Track OOS *trade count* as a guardrail metric.
2. **Get real data.** Allow `huggingface.co` in the environment's network policy (or
   pre-stage `data/` on the runner) so validation reflects actual Polymarket
   microstructure.
3. **If `logit_flow_z` is revisited:** replace the expanding stats with
   `rolling(window=48)` to remove the stale-mean bias; bound |ℓ| more tightly
   (ε = 1e-2); and use the trade-level aggressor sign instead of the price change,
   if the quant parquet exposes it.
4. **Make features incremental.** Cache cumulative sums so each step is O(1) rather
   than recomputing over the full history.
5. **Prune redundant price-space features.** RSI and MACD are ρ ≈ 0.82 collinear,
   and MACD and ATR are ρ ≈ −0.80. Test removing one of each pair.
