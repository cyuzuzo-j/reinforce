# EVALUATION — `experiment/feature-eng-2026-11-28`

**Verdict from the reviewer: do not merge the features into the default observation set.**
Merge the bug fix and the evaluation tooling on their own if you want them.


> **Archived 2026-12-21 on merge into `main`.** To avoid a registry clash with
> `polymarket_gym/features/logit_momentum.py`, the feature evaluated below as
> `logit_momentum_z` is registered as **`logit_momentum_z_20261128`**. The code is
> unchanged. Scripts and artifacts moved to `*_20261128` paths. Both features stay
> **opt-in only** (via `--extra-features`); `EnvConfig.extra_features` still defaults to `()`.

## 1. Context and overview

Two causal features were added through the registry
(`polymarket_gym/features/probability_space.py`). Neither duplicates an existing technique or
hyper-parameter (see `docs/daily_plans/plan_20261128.md` §0):

| feature | formula | params |
|---|---|---|
| `logit_momentum_z` | `clip( Σ_{i<k} Δlogit(p)_{t-i} / (rolling_std_w(Δlogit)_t · √k + δ), ±5 )` | k=8, w=48, min_periods=8 |
| `signed_flow_z` | `F_t = Σ_{i<h} sign(Δp)·log1p(vol_usd)`; `clip( (F_t − expanding_mean(F)_t) / (expanding_std(F)_t + δ), ±5 )` | h=6, min_periods=12 |

The idea: Polymarket prices are probabilities, so information should be roughly additive in
log-odds. Scaling by volatility turns momentum into a drift t-statistic. Signed volume stands in
for aggressive order flow.

Engineering:
* Only `rolling` and `expanding` statistics are used. NaNs are forward-filled, then set to 0
  (neutral) during warm-up. Every function is under 60 lines, each feature runs more than two
  runtime `assert`s, and ruff is clean on every file this branch touches.
* There are 14 new tests in `tests/test_probability_features.py`:
  * prefix-invariance (no look-ahead) at 29 cut points;
  * a future-perturbation test;
  * a shifted-target test (`y_t = close_{t+1} − close_t`);
  * a power check showing the prefix test catches a deliberately leaky `shift(-1)` feature;
  * a `check_env` run with `reset()` and `step()`, where the observation `window` has shape
    `(lookback, 9)`.
* I fixed a bug that already existed on `main`: `tests/test_features.py::_fresh_registry` reset
  the wrong `_discovered` flag, which left the registry empty. That caused **5 test failures on
  `main`**. The full suite now passes: **58 passed**.

## 2. Metrics

### 2.1 The data is synthetic, so these numbers say nothing about alpha

`huggingface.co` is blocked by this session's egress proxy (HTTP 403), so the real
SII-WANGZJ sample could not be built. Training ran on
`scripts/build_synthetic_sample_20261128.py --n-markets 40`:
* logit random walks with occasional ×15 shocks;
* YES payoff drawn from the final probability, so the markets are calibrated (a martingale);
* **no planted alpha**.

The honest expected result is "no edge", and that is what came out.

### 2.2 Setup

* `scripts/train.py` ran real SB3 PPO on PyTorch 2.15 (CPU) with `MultiInputPolicy` and the
  Conv1d `PolicyFeatures` extractor.
* 80k timesteps, 2 envs, `n_steps=1024`, `batch=256`, seeds {0, 1}.
* Baseline used `extra_features=()`. Treatment used `(logit_momentum_z, signed_flow_z)`.
* The split is chronological (`chronological_split`): 32 train markets and the 8 latest by
  `end_date` for eval, with no shuffling.
* Out-of-sample numbers come from `scripts/evaluate_policy_20261128.py`: one deterministic rollout per
  held-out market, including terminal settlement.
* Debugging attempts used: **0 / 3**.

### 2.3 Out-of-sample results (8 held-out markets)

| run | mean total return | median | cross-market Sharpe (mean/sd of returns) | mean per-bar Sharpe |
|---|---|---|---|---|
| buy & hold | **+0.110** | −0.465 | **+0.076** | 0.0214 |
| flat | 0.000 | 0.000 | 0.000 | 0.0000 |
| baseline s0 | −0.035 | −0.465 | −0.028 | 0.0204 |
| baseline s1 | 0.000 | 0.000 | 0.000 | 0.0000 |
| treatment s0 | −0.175 | −0.529 | −0.164 | 0.0203 |
| treatment s1 | −0.159 | 0.000 | −0.183 | 0.0162 |

Per-market returns are in `docs/daily_plans/results_20261128/`.
* baseline s0 is buy & hold on 7 of 8 markets; baseline s1 stays flat throughout.
* treatment s0 and s1 are mixtures of the two, with some early exits.
* Mean over seeds: **baseline −0.017 vs treatment −0.167, a Δ of −0.15**.
* Per-market returns are roughly ±1 to 2.4 (binary settlement), so the standard error of that Δ
  is about 0.4 with n=16. **The difference is not statistically significant in either
  direction.**
* No PPO policy beat buy & hold.

`EvalCallback` mean reward at 20k, 40k, 60k and 80k timesteps, over 3 episodes per point:

| run | 20k | 40k | 60k | 80k |
|---|---|---|---|---|
| baseline s0 | −1000 | −1000 | 125 | 92 |
| baseline s1 | 0 | 0 | 0 | 0 |
| treatment s0 | −68 | −1000 | −103 | −171 |
| treatment s1 | −615 | 449 | −643 | 316 |

These swing with whichever 3 markets the evaluator happened to sample, which confirms the
numbers are noise.

### 2.4 Feature diagnostics

From `scripts/feature_ic_report_20261128.py`: Spearman IC against the forward 4-bar change in log-odds.

| split | IC `logit_momentum_z` | IC `signed_flow_z` | IC existing `log_return_momentum` |
|---|---|---|---|
| train (n=7552) | +0.018 | −0.027 | −0.005 |
| eval (n=1888) | **−0.052** | **−0.072** | −0.023 |

* The sign of `logit_momentum_z` flips between train and eval. That is a textbook
  non-stationarity or noise signature.
* Correlation between features: ρ(`logit_momentum_z`, `log_return_momentum`) ≈ **0.63**,
  ρ(`logit_momentum_z`, `signed_flow_z`) ≈ 0.50.
* Neither feature ever hits the ±5 clip on this data.

### 2.5 Cost

Treatment training wall-clock time was about **10.6 min, against 1.8 min for the baseline (≈6×
slower)**. Both features are recomputed over the *entire* history on every `step()`, which is
O(T) per step and O(T²) per episode.

## 3. Adversarial pleading (Reversing Chain-of-Thought)

*Reviewer persona: I start from a catastrophic P&L and work backwards to the market structure
that would produce it with these features.*

**Step 1: the loss.** Suppose the agent keeps buying YES at 0.85–0.95 after a spike in
`logit_momentum_z` and gets settled at 0. At these prices one wrong resolution erases the gains
from 6 to 20 correct ones.

**Step 2: what market produces that?** A market where late, sharp log-odds moves are
*liquidity or manipulation events*, not information:
* a whale walks a thin book;
* an "obvious" outcome gets bid up by retail just before a surprise resolution;
* resolution-source ambiguity creates a jump that later reverses.

In log-odds space, a 1¢ move at p=0.95 is ~3.4× the logit move of the same 1¢ at p=0.80, and
~5.3× the move at p=0.50. **The logit transform is designed to amplify exactly the price region
where the order book is thinnest and payoffs are most asymmetric.** Volatility standardisation
does not save it: after a quiet stretch, σ is small and a single whale print produces |z|≈5.
`signed_flow_z` then *confirms* the move, because the whale's own volume is signed in the same
direction. The two features are therefore not independent evidence. Their ρ≈0.5 is the
quantitative form of the same failure.

**Step 3: why our tests would not catch it.** The leakage tests prove *causality*, not
*robustness*. They are satisfied by any causal feature, including useless or harmful ones. The
synthetic generator is a calibrated martingale with symmetric shocks. It contains no
manipulation, no thin-book asymmetry near 0/1, and no pre-resolution drift, so the regime above
is completely absent from validation.

**The specific case against merging:**
1. **No evidence of edge.** Out of sample, the treatment is −0.15 worse in mean return than the
   baseline (not significant). It loses to buy & hold. Its IC changes sign from train to eval.
   "Plausible theory" plus "not provably harmful on fake data" is not grounds to merge.
2. **Non-stationarity by construction.** `signed_flow_z` uses an *expanding* mean and std.
   Early in an episode the statistics come from 12–30 bars, so the scale of z drifts as the
   market ages. The policy sees a feature whose meaning changes with `time_to_resolution`,
   which is itself in the observation. Expect spurious interaction effects. Expanding
   normalisation is also per-episode, so a market that starts with a burst of one-sided flow
   gets a persistently biased baseline.
3. **Collinearity and redundancy.** ρ≈0.63 with `log_return_momentum`, and the base window
   already holds `log_return` for all 32 lookback bars. A Conv1d over 32 bars of `log_return`
   can learn a rolling sum and a rolling variance itself. The new channels add parameters, not
   information. That adds to the dimensionality burden with only 32 training markets: ~7.5k
   bars, heavily autocorrelated.
4. **Sign-only flow is a crude Lee–Ready proxy.** `sign(Δclose)` on 1h bars throws away
   intrabar direction. A flat close (common in illiquid markets) sets the bar's volume to 0
   flow. That is a silent information loss and not documented as a risk anywhere except here.
5. **Clipping at ±5 is never exercised.** Zero clipped rows on synthetic data means the tail
   behaviour, which is where the catastrophic case lives, is completely untested.
6. **Operational cost.** Training is ≈6× slower because of the O(T) recompute per step. At the
   default 2M timesteps that is hours of extra compute for no measured gain.
7. **Evaluation power is negligible.** 8 eval markets × 2 seeds on synthetic data cannot
   separate a 0.15 return difference from noise (SE ≈ 0.4). Any conclusion either way is
   unwarranted, *including the optimistic one in the plan*.

Merge-safe parts of this branch:
* the `_fresh_registry` test fix (it restores 5 failing tests on `main`);
* `scripts/evaluate_policy_20261128.py` (real OOS Sharpe and return);
* `scripts/build_synthetic_sample_20261128.py` (offline smoke-testing).

The features can stay registered. They are opt-in through `--extra-features` and change
nothing by default. They should not be promoted into any default configuration.

## 4. Next steps (from today's telemetry)

1. **Get real data first.** Allow `huggingface.co` in the environment network policy, or
   pre-stage `data/*.parquet`. Until then, every RL result is meaningless for alpha. Re-run this
   exact A/B on ≥200 real markets before touching the features again.
2. **Fix the O(T²) cost before running any more feature experiments.** Cache full-history
   feature series per episode inside the feed and slice per step (`compute()` is already
   prefix-invariant, which is proven by test, so caching is safe). That is roughly a 6× speedup.
3. **Ablate, don't bundle.** Run `logit_momentum_z` alone and `signed_flow_z` alone, ≥5 seeds
   each, and report the paired Δ per market with a bootstrap CI.
4. **Replace the expanding z in `signed_flow_z` with a rolling one** (e.g. 72 bars) and compare
   across episode age, to test the non-stationarity critique (§3.2).
5. **Stress tests:** synthetic markets with injected whale prints near p∈[0.85, 0.95] followed
   by reversal, to measure how often the policy buys the spike (§3 RCoT scenario).
6. **Raise PPO's evaluation power:** `n_eval_episodes` = all eval markets rather than 3. The
   current `EvalCallback` curve is dominated by which 3 markets it sampled.
