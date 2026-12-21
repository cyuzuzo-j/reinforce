# EVALUATION — `experiment/feature-eng-2026-11-29` — `logit_velocity_z`

> **Merge note (2026-12-21):** merged into `main` as an **opt-in** feature only
> (`EnvConfig.extra_features` defaults to `()`; enable with
> `--extra-features logit_velocity_z`). Shared paths kept `main`'s versions: the root
> `EVALUATION_README.md`, `plan_current.md`, `scripts/build_synthetic.py`, and
> `scripts/evaluate_holdout.py`. This run's versions live at dated paths. The
> `_fresh_registry` fix described below was already on `main` in equivalent form.
> Later features on `main` (e.g. `logit_momentum_z`) are likely collinear with this one;
> check rank correlation before enabling them together.

> **Reviewer verdict: DO NOT MERGE THE FEATURE AS A DEFAULT.** Merge the
> infrastructure (registry test fix, leakage tests, holdout evaluator, IC
> diagnostic). Keep `logit_velocity_z` opt-in until it is tested on real data.
> Every number below comes from a **synthetic** dataset, because the
> HuggingFace source was blocked by the sandbox egress proxy (HTTP 403).

## 1. Context & Overview

Plan: `docs/daily_plans/plan_2026-11-29.md`. Implementation:
`polymarket_gym/features/logit_velocity.py` (registered via `@register`;
opt-in through `EnvConfig.extra_features` / `--extra-features logit_velocity_z`).

```
p_t  = clip(close_t, 1e-4, 1-1e-4)
l_t  = ln(p_t / (1 - p_t))                    # log-odds
d_t  = l_t - l_{t-1}
V_t  = l_t - l_{t-6}                          # 6-bar log-odds velocity
σ_t  = rolling_std_48(d)  (min_periods=8), else expanding_std(d) (min_periods=2)
z_t  = clip(V_t / (σ_t·√6 + 1e-6), -5, 5);   NaN → ffill → 0
```

Rationale: evidence aggregates additively in log-odds, so log-odds is the
natural space for momentum on a bounded probability. Dividing by trailing
increment volatility makes the signal comparable across markets. Only trailing
and expanding statistics are used; nothing global.

Other changes on this branch:
* **Bug fix (pre-existing):** `tests/test_features.py::_fresh_registry` evicted
  `features.registry` from `sys.modules`. Re-imported features then registered
  into an orphaned dict, and 5 tests failed on `main` (`available: []`).
  It now keeps `base` and `registry` loaded and resets the registry module's own state.
* `tests/test_logit_velocity.py` contains: prefix-invariance (6 cut points),
  future-garbage perturbation, the **shift(-1) target test** (|corr| < 0.03 on an
  i.i.d. log-odds walk, with a deliberately leaky control that must exceed 0.25),
  a NaN/bound check, a sign check, and Gymnasium `check_env` + reset/step shape checks.
* `scripts/build_synthetic_20261129.py`: a Polymarket-schema generator. Half the markets
  are an i.i.d. log-odds walk (null); the other half have AR(1) log-odds
  increments (φ=0.97 at trade level), which is a **positive control** for momentum.
* `scripts/evaluate_holdout_20261129.py`: deterministic rollout on *every* market in the
  chronological holdout (not SB3's 3-episode sample). Reports return, per-step Sharpe and long fraction.
* `scripts/feature_ic.py`: rank IC of causal features vs the `shift(-1)` log-odds return.

Test suite: **56 passed** (`python3.13 -m pytest`). New and touched files lint clean under `ruff`.

## 2. Metrics

Data: 120 synthetic markets, 240 h each, 1 h bars. Chronological split by
`end_date`: 96 train / 24 eval (the latest markets), with no shuffling.
Raw artefacts are in `docs/experiments/2026-11-29/`.

### 2a. Model-free IC (Spearman, feature_t vs log-odds return_{t+1})

| split / regime | logit_velocity_z | log_return_momentum | rsi |
|---|---|---|---|
| train / null | −0.003 | −0.002 | +0.005 |
| eval / null  | +0.014 | +0.017 | −0.000 |
| train / ar1  | 0.637 | 0.634 | 0.396 |
| eval / ar1   | 0.660 | 0.666 | 0.421 |
| eval / all   | 0.443 | 0.441 | 0.277 |

On the null markets IC ≈ 0, which is consistent with no leakage. On the positive control
the new feature is **indistinguishable** from the existing `log_return_momentum`.
Their Spearman correlation is **0.88** (Pearson 0.63).

### 2b. Rule-based positive control through the real env (fees 10 bps, next-bar fills, 24 eval markets)

| policy | mean ep. return | hit rate | per-step Sharpe |
|---|---|---|---|
| buy & hold | +429 | 0.58 | 0.026 |
| long iff `logit_velocity_z > 0` | **+4 946** | 0.67 | 0.074 |
| long iff `logit_velocity_z > 1` | +3 772 | 0.67 | **0.076** |
| long iff `logit_velocity_z > 2` | +1 653 | 0.67 | 0.065 |
| long iff `log_return_momentum > 0` | +4 618 | 0.67 | 0.071 |
| long iff `log_return_momentum > 0.05` | +4 718 | 0.58 | 0.073 |

### 2c. PPO via `scripts/train.py` (SB3 PPO, PyTorch, CNN extractor), 120k steps, 2 seeds

| arm | seed | holdout mean return | per-step Sharpe | long frac | EvalCallback mean @120k |
|---|---|---|---|---|---|
| baseline | 0 | 0.0 | 0.000 | 0.00 | 0.0 |
| baseline | 1 | 0.0 | 0.000 | 0.00 | 0.0 |
| +logit_velocity_z | 0 | +508 | 0.018 | 0.88 | 3 404 |
| +logit_velocity_z | 1 | 0.0 | 0.000 | 0.00 | 0.0 |

Policy entropy stayed at ≈1.06–1.09 nats, against a uniform maximum of ln 3 = 1.099,
so **PPO did not learn** at this budget in either arm. Three of four runs end
in the deterministic "never buy" argmax. The one run that trades (lvz s0) is a
near-buy-and-hold policy (88% long), and its Sharpe (0.018) is *below* buy-and-hold (0.026).
**No Sharpe or return gain can be attributed to the feature from RL training.**

Throughput: the feature arm ran at ≈50 steps/s vs ≈145 steps/s for the baseline.
`spaces._extra_features_block` rebuilds a DataFrame and recomputes every
feature over the *whole* history on every `step()`, which is O(T²) per episode.

## 3. Adversarial Pleading (Reversing Chain-of-Thought)

*Start from the catastrophe and work backwards to what would cause it.*

**Catastrophe:** a live agent built on `logit_velocity_z` buys YES at 0.93 on a
z = +5 spike, the market resolves NO, and it loses 93% of the position. It does this
repeatedly across markets.

**Market hypothesis that produces it:**
1. **Mean-reverting microstructure, not momentum.** On real Polymarket, hourly
   moves are often thin-book prints, a whale sweeping one side, or wash/arb flow that reverts
   within hours. Then the sign of the true IC is *negative*. Our only positive evidence
   comes from a generator we **built to contain momentum** (AR(1), φ=0.97). The
   positive control proves the plumbing works. It is **zero** evidence of alpha.
2. **Log-odds explodes near the boundaries.** At p = 0.99 a one-tick move is
   Δl ≈ 0.1, while at p = 0.5 the same tick is Δl ≈ 0.004. In near-resolved markets
   σ_t is estimated from a few noisy ticks; when a quiet period shrinks σ_t, one
   print saturates z at ±5. The clip hides the problem without fixing it. The
   feature is most "confident" exactly where payoff convexity is worst: buying at
   0.97 risks 0.97 to make 0.03.
3. **Non-stationarity of σ.** Volatility in prediction markets is driven by news
   and rises as resolution approaches. A 48-bar trailing σ lags regime changes,
   so z is systematically inflated right after a calm-to-news transition, which is the
   moment of maximum adverse selection against informed traders.
4. **Collinearity / redundancy.** Spearman 0.88 with `log_return_momentum`, and
   the base window already contains raw `log_return` over 32 bars. A Conv1d
   can approximately learn a 6-bar sum. Adding a collinear channel adds variance
   to the first conv layer and no new information. The +7% mean-return edge
   over `log_return_momentum` in table 2b comes from **24 markets with no
   confidence interval**, at a threshold chosen in-sample on the eval set. That is
   exactly the kind of number that disappears out of sample.
5. **Dimensionality / overfitting.** Each extra channel adds 32 values to
   the observation. With few markets (96 train), the agent can memorise
   market-specific z trajectories. The policy that "won" (lvz s0) is buy-and-hold
   in disguise; its eval-callback score of 3 404 uses only 3 episodes.
6. **Operational risk.** The 3× slowdown is O(T²). Over long-lived markets
   (thousands of bars) it will make training or live inference latency unacceptable.
   That is a latent production incident, even though it is not a correctness bug.
7. **Evaluation weakness.** Two seeds, 120k steps, an RL agent that never left the
   uniform policy, and synthetic data. A reviewer cannot distinguish any of the
   PPO numbers from noise.

**Argument against merging the feature as a default:** the feature is causal
(the tests prove it) and correctly engineered. But the only empirical support
for its edge is circular, coming from a positive-control dataset built to contain
momentum. On that dataset it is statistically indistinguishable from an
existing feature. It amplifies noise near the price boundaries, where losses are
most convex, and it triples step cost. It belongs behind the opt-in flag until
it beats `log_return_momentum` on real, chronologically held-out Polymarket
markets, with confidence intervals.

## 4. Next Steps (prescribed by today's telemetry)

1. **Get real data.** Allow-list `huggingface.co` for the routine's environment,
   or pre-stage `data/*.parquet`. Re-run `scripts/feature_ic.py` on real markets
   first. If eval IC ≤ 0, try the **mean-reversion** sign or kill the feature.
2. **Fix the RL budget/learning problem before testing any more features.** Normalise
   reward (e.g. `VecNormalize(norm_reward=True)` or reward / initial_cash), raise
   steps to ≥1M, and use ≥3 seeds. Until PPO leaves the uniform policy, A/B
   feature tests through RL are uninformative.
3. **Make features incremental.** Cache per-episode feature columns at
   `reset()` (they are causal, so precomputing on the full bar series and slicing
   is leakage-free, as proved by the prefix-invariance test), or compute only on
   `history.tail(lookback + warmup)`. Target: parity with baseline throughput.
4. **Prune collinearity.** If both features are kept, replace
   `log_return_momentum` with `logit_velocity_z` rather than stacking them, and
   check the pairwise rank correlation matrix of all registered features.
5. **Boundary guard.** Test a variant that shrinks z by `4·p·(1−p)`, or a
   `σ` floor tied to the tick size, to suppress boundary saturation (1.8% of
   bars hit the ±5 clip today).
6. **Lint debt.** `ruff` reports 24 pre-existing issues in `rsi.py`, `trend.py`,
   `volatility.py`, `registry.py`, `__init__.py` and older tests. Fix them in a separate cleanup PR.
