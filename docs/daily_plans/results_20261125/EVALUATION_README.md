# EVALUATION — `experiment/feature-eng-2026-11-25-logit-flow-z`

**Verdict: DO NOT MERGE the feature into the default observation set.** The infrastructure fixes and the
leakage-test harness are worth keeping; the alpha claim is unsupported.

> **Status on `main` (merged 2026-12-21): opt-in only, unvalidated.** On `main` this transform is registered as
> **`logit_flow_z_20261125`**, because a later run (2026-12-11, `logit_flow_20261211.py`) already owns the
> name `logit_flow_z`. Wherever this report says `logit_flow_z`, it means this run's feature. It is *not* in any
> default observation set (`EnvConfig.extra_features` defaults to `()`) and is used only if someone passes
> `--extra-features logit_flow_z_20261125`. The run's files were moved to date-suffixed paths (`*_20261125`)
> so they don't collide with later runs on `main`.

## 1. Context & overview

New registered transform `logit_flow_z` (`polymarket_gym/features/logit_flow_20261125.py`). Full plan: `docs/daily_plans/plan_20261125.md`.

```
ℓ_t  = logit(clip(close_t, 1e-4, 1-1e-4))
w_t  = log1p(volume_usd_t)
M_t  = Σ_{i<12} w_{t-i}·Δℓ_{t-i} / Σ_{i<12} w_{t-i}             (rolling, causal)
z_t  = clip((M_t − mean(M_<t)) / std(M_<t), −5, 5)               (expanding, min_periods=24, shift(1))
NaN  → ffill → 0.0  (neutral "no abnormal flow" prior)
```

Thesis: in log-odds space, moves carried by heavy volume reflect informed flow and persist. An expanding
z-score keeps each market's volatility regime comparable without global (look-ahead) statistics.

Also in this branch:
* **Bug fix:** `tests/test_features.py::_fresh_registry` reset `features._discovered` on the *package*, not on the
  registry module, so 4 pre-existing tests failed with an empty registry. It now resets `registry` state and keeps
  `base`/`registry` modules loaded.
* `scripts/make_synthetic_sample_20261125.py`: a synthetic dataset in the real loader schema (see the data caveat below).
* `scripts/eval_backtest_20261125.py`: a deterministic out-of-sample backtest that reports Sharpe and returns.

### Leakage proofs (all passing; `pytest`: 54 passed)
| Test | What it proves |
|---|---|
| `test_prefix_invariance_proves_no_lookahead` | feature(hist[:t+1])[t] == feature(hist)[t] bit-exactly for all t |
| `test_future_perturbation_leaves_past_untouched` | Randomising bars ≥ cut leaves values < cut identical (3 cuts) |
| `test_forward_shifted_target_is_uncorrelated` | On an i.i.d. walk, \|corr(z_t, r_{t+1})\| < 4/√n, while corr(z_t, r_t) > 0.2, so the test has power |
| `test_zscore_excludes_current_observation` | The expanding moments at t use only x_<t |
| `test_env_check_with_logit_flow` | `gymnasium` `check_env` passes; obs window is (lookback, 7+1) on reset/step |

## 2. Metrics

### ⚠️ Data caveat (read first)
`huggingface.co` is **blocked by this session's network policy**, so the real Polymarket sample could not be built.
All training used **60 synthetic markets**: a log-odds Brownian bridge to the resolved outcome, plus i.i.d. trade
noise, with lognormal volume **independent** of price, so no flow edge was planted. Per bar this setup carries no edge
for the thesis by construction. **Nothing below is evidence about real markets.**

### Setup
`scripts/train.py`, which is real SB3 PPO on PyTorch 2.15 (CPU). 60k timesteps, 2 envs, seeds {0, 1}. The split is
`chronological_split` by `end_date`: 48 train / 12 eval markets, no shuffling. The backtest is one deterministic
episode per eval market (4,300 bars) with annualised bar-level Sharpe.

| Run | OOS Sharpe | Mean ep. return | Hit rate | Action mix (sell/hold/buy) | EvalCallback rewards (6 evals) | Final train `ep_rew_mean` |
|---|---|---|---|---|---|---|
| baseline s0 | 0.00 | 0.00% | 0% | 1.00 / 0 / 0 | 0, 0, 0, 0, 0, 0 | −136 |
| baseline s1 | **0.34** | +0.31% | 17% | 0.91 / 0 / 0.09 | 0, 33.9, 3.0, 110.4, −12.5, 20.9 | −182 |
| logit_flow_z s0 | 0.00 | 0.00% | 0% | 1.00 / 0 / 0 | −17.3, −18.3, 11.8, 0, 0, 0 | −232 |
| logit_flow_z s1 | 0.00 | 0.00% | 0% | 1.00 / 0 / 0 | 26.9, −11.3, 0, 0, −1.3, 0 | −224 |

**Gain from `logit_flow_z`: none.** Both treatment seeds collapsed to the degenerate "never hold a position"
policy. Their stochastic training reward was worse than baseline's (−228 vs −159 average). With n = 2 seeds none
of these differences are statistically meaningful, including baseline s1's 0.34 Sharpe.

### Offline feature diagnostics (18,157 bars, 60 markets)
| Statistic | Value | Reading |
|---|---|---|
| Spearman IC(z_t, Δℓ_{t+1}) | **−0.078** | *Negative*: the opposite of the persistence thesis |
| Spearman IC(log_return_momentum, Δℓ_{t+1}) | −0.078 | Identical, so the volume weighting adds ~0 |
| Per-market IC | mean −0.085, sd 0.058, 93% of markets < 0 | Consistent sign: bid-ask-bounce mean reversion of last-trade closes |
| corr(z, log_return_momentum) / corr(z, rsi) | 0.48 / 0.63 | Heavily collinear with existing features |
| Fraction of rows imputed to 0 | 7.9% | Warm-up rows (first ~25 bars of every episode) |
| Env `step()` latency | 0.08 ms → **3.72 ms (46×)** | Training throughput fell ~7× |

## 3. Adversarial pleading (RCoT): why this should be rejected

*Reversing the chain:* start from a catastrophic drawdown and ask which market would produce it.

1. **The sign of the edge is unknown, and the data we have says it is wrong.** The feature assumes high-volume
   log-odds drift persists. The only data available shows the opposite (IC −0.078, negative in 56 of 60 markets),
   because last-trade closes bounce within the spread. An agent that learns "follow z" buys tops. The catastrophic
   regime is a thin market where one whale pushes the price and the move then reverses. That flow has the largest
   `w_t` and the largest z, and it reverts hardest.
2. **The volume weighting is cosmetic.** `w = log1p(volume)` compresses a 1000× volume spread into ~7×, and the
   12-bar *weighted mean* largely cancels it. Empirically the IC equals the unweighted momentum IC to 3 d.p. We added a
   column, a 46× latency cost and a hyper-parameter surface for no measured information.
3. **Collinearity and the curse of dimensionality.** ρ = 0.63 with RSI and 0.48 with momentum, on top of the base
   `log_return` column. With 48 training markets and a 32×8 window, PPO's CNN/MLP extractor gets another redundant
   axis to overfit. Both treatment seeds converged to the trivial policy faster, which is consistent with noisier
   gradients from redundant inputs. That is a hypothesis, not a proven mechanism.
4. **Non-stationarity of the expanding z-score.** Prediction markets are **not** stationary. Log-odds volatility
   explodes as resolution nears and prices hit the clip at ±9.2. An *expanding* σ is dominated by the calm early
   regime, so late-life z values saturate at ±5 exactly when the cost of a wrong call is largest (positions settle at
   0 or 1). Conversely, after a resolution-news spike σ is permanently inflated and the feature goes deaf.
5. **Episode-relative statistics are not comparable across resets.** `history_df` restarts every episode, so the same
   bar gets a different z depending on where the episode began. The first ~25 bars are imputed to 0 (7.9% of rows).
   The agent cannot tell "no signal" apart from "not warmed up".
6. **Logit clipping hides microstructure artefacts.** With ε = 1e-4, a 0.9999 → 0.9998 tick is Δℓ ≈ 0.69, the size
   of a 0.50 → 0.67 move. Near-resolved markets generate enormous spurious z values from single-tick noise.
7. **The evidence is not admissible.** The data is synthetic, there are 2 seeds, 60k steps, and the policies are
   degenerate. Merging on this telemetry would be p-hacking in reverse: there is no result to overfit *to*, which is
   itself the reason not to merge.

## 4. Next steps (prescriptive, from today's telemetry)

1. **Unblock real data first.** Allow `huggingface.co` in the environment network policy, or pre-stage
   `data/markets.parquet` and `quant_sample.parquet`. Any further feature work on synthetic bars is not informative.
2. **Fix the degenerate-policy problem before testing features.** 3 of 4 runs learned "never trade". Try a larger
   `ent_coef` (0.01 → 0.05), longer training (≥ 500k steps) and ≥ 5 seeds. Otherwise feature A/Bs cannot be resolved.
3. **Test the sign, not the feature.** Since IC < 0, the next hypothesis is a *mean-reversion* signal: z of
   (close − VWAP_bar) in log-odds, or a bounce estimator such as Roll's spread from the autocovariance of Δℓ.
   Gate it on IC > 0 out of sample before any RL run.
4. **Replace the expanding window with a rolling one** (e.g. 72 bars) or a time-to-resolution-conditioned σ, to
   address the non-stationarity in point 4 above.
5. **Performance:** cache the `_history_to_df` conversion and compute features incrementally (O(1) per step). The
   current O(T) per-step pandas rebuild caps throughput at ~1/7 of baseline.
6. **Prune** `sma_close` (an unnormalised price level) and one of RSI/momentum, given the collinearity measured above.
