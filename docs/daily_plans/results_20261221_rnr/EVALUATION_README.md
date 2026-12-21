# Evaluation: `experiment/feature-eng-2026-12-21-range-noise-ratio`, feature `range_noise_ratio`

**Reviewer verdict: DO NOT MERGE into the default observation set.** The feature
is causal, tested, lint-clean and opt-in. The RL A/B could not tell the arms
apart, because every policy collapsed to "never trade". The offline IC on null
data is noise, as it should be. **There is no evidence of alpha, and there cannot
be until real data is reachable.**

## 1. Context and overview

**Why this family.** STATE 1 found 30 registered features. Apart from the six
equity indicators and Chaikin money flow, every addition since 2026-11-25 has
been a *directional* logit-space statistic. `logit_momentum_z` has been rebuilt
5 times, and the VWAP and flow variants about 8 times. All 14 previous
evaluations said "do not merge". Today's feature deliberately leaves that
family. It is a **volatility-structure ratio**: it has no sign, and it describes
the regime rather than the direction.

**Definition** (`polymarket_gym/features/range_noise_ratio.py`, W = 24, min_periods = 8, δ = 1e-10):

```
P_t   = (ln H_t − ln L_t)² / (4 ln 2)                 per-bar Parkinson variance
r_t   = ln C_t − ln C_{t−1}                             (first bar → 0)
NR_t  = ln[(rollmean_W(P)_t + δ) / (rollmean_W(r²)_t + δ)]
out_t = clip(ffill(NR_t).fillna(0), −5, 5)  as float32   (warm-up and idle windows → last value → 0)
```

**Hypothesis.** Under a pure diffusion, E[P] = E[r²], so NR ≈ 0. NR > 0 means
"churning": wide intrabar ranges but closes that don't travel, which suggests
liquidity-provider ping-pong and mean reversion. NR < 0 means "travelling":
closes jump between bars, which suggests information arrival and continuation.
The idea is that the policy can use it to gate the directional columns it
already has.

**Engineering checks**
- It is registered via `register(RangeNoiseRatio())`, and the column name equals the registry name.
- The env observation becomes `(lookback, 7 + 1)`. `check_env`, `reset()` and `step()` are all tested.
- 4 runtime asserts: length, no NaN, shape, and finite values. Every function is under 60 lines, there are no loops, and it is vectorised pandas.
- It uses only `.rolling(W)` over `history_df`. There is no global `.mean()` or `.std()`.
- `ruff check` passes on every file this branch adds.

## 2. Metrics

### 2.1 Tests: 12 new, and the full suite passes
| Test | What it proves |
|---|---|
| `test_truncation_invariance[t∈{5,30,120,299}]` | The value at t from `history[:t+1]` is bit-identical to the value from the full history |
| `test_future_shock_does_not_leak` | Halving the OHLC prices of every bar ≥ 150 leaves bars < 150 bit-identical |
| `test_shifted_target_cannot_enter_feature` | Appending `r.shift(-1)` (future return) leaves the feature identical, and \|ρ\| < 0.3 |
| `test_sign_churn_vs_travel` | Planted churn gives > 0 everywhere, and planted travel gives < 0 everywhere |
| `test_idle_market_is_zero`, `test_warmup_is_zero` | The imputation policy works |
| `test_env_reset_step_shapes` | Gymnasium API compliance |

### 2.2 Bounded RL A/B (`scripts/train.py`, real SB3 PPO on PyTorch)
- **Data: synthetic.** `huggingface.co` is still blocked by the network policy
  (403, re-checked today). `scripts/make_synthetic_sample.py --n-markets 40 --seed 0`
  generates a logit random walk bridged to the outcome, with no planted signal, so it is a null dataset.
- **Split:** `chronological_split` on `end_date` gives 32 train and 8 eval markets. No shuffling.
- **Training:** 60k timesteps, 1 env, `n_steps=512`, `batch=128`, seeds 0 and 1. Debug attempts used: **0/3**.

| Arm | Train `ep_rew_mean` (stochastic, last) | EvalCallback mean @10k…60k | OOS mean return | OOS episode Sharpe | OOS trades / mkt | Wall-clock |
|---|---|---|---|---|---|---|
| base s0 | −130 | 0, 0, 0, 0, −1000, 0 | 0.00 % | 0.000 | 0.00 | 98 s |
| base s1 | −220 | −75.5, 0, 0, 0, 0, 0 | 0.00 % | 0.000 | 0.00 | 93 s |
| treat s0 | +7.3 | 0 × 6 | 0.00 % | 0.000 | 0.00 | 392 s |
| treat s1 | −70.4 | 0 × 6 | 0.00 % | 0.000 | 0.75 | 397 s |

**Reading:** all four deterministic policies are flat on the hold-out, so Sharpe
is 0 and nothing can be concluded. The treatment's less-negative *stochastic*
train reward means only that it explored less. It is not a skill signal. Raw
JSON is in `docs/daily_plans/results_20261221_rnr/`.

### 2.3 Offline information (`scripts/regime_ic_20261221.py`, Spearman)
| | Train (n = 8446) | Eval (n = 2285) |
|---|---|---|
| IC(NR_t, reversal = −r_t·r_{t+1}) | +0.003 | **−0.036** |
| IC(NR_t, \|r_{t+1}\|) | +0.019 | +0.013 |
| ρ(NR, `logit_efficiency_ratio`) | 0.013 | −0.103 |
| ρ(NR, `atr`) / `hl_range` / `rv` | 0.018 / 0.036 / 0.058 | −0.045 / 0.094 / 0.023 |

The 2σ band at n = 2285 is about ±0.042. The reversal IC **flips sign** out of
sample and sits inside the noise band. This is the correct answer on null data:
the feature does not invent predictability. It also proves nothing about real
data.

## 3. Adversarial pleading (case against merging)

**Reversing the chain of thought: what market makes this feature lose catastrophically?**
Start from the worst outcome: the agent goes all-in against a move that then
resolves to 0. Ask what NR would read just before that. Prediction markets spend
most of their lives in a **quiet, bid-ask-bounce regime**: one-tick prints
alternate between bid and ask, so H − L ≈ the spread while closes barely move.
That gives **NR ≫ 0, "churning, fade moves"**. A resolution-relevant news shock
then arrives as the *first* bar of a jump. The trailing 24-bar window is still
dominated by the bounce regime, so NR still says "fade". The feature is
systematically **late by up to W bars at exactly the moment that matters**, and
it signals mean reversion at the start of the one move that takes the price to
0 or 1. With binary payoffs, one such fade wipes out the episode. That is
exactly the −1000 EvalCallback reading seen in base s0 above.

**Specific defects a reviewer should reject on**
1. **It measures microstructure plumbing, not information.** On real Polymarket
   bars the Parkinson term is driven by the **tick size and spread**, not
   volatility. A 1¢ bounce at p = 0.02 is ln(0.03/0.02) ≈ 0.41 in log space,
   which inflates P_t enormously at low prices. Parkinson is also **biased
   downward when a bar has few trades** (a bar with 1 trade has H = L and P = 0
   while r ≠ 0). So NR is largely a proxy for **n_trades and price level**,
   both of which the env already exposes (`n_trades_z`, `close`). The low
   collinearity in §2.3 is an artefact: the synthetic generator draws H and L
   from independent Gaussian jitter around the path with Poisson(6) trades per
   bar, which real markets do not do.
2. **Wrong space for a bounded asset.** The formula uses log *price*, not
   log-odds. Near p → 1 both variances shrink and near p → 0 both explode, so
   the ratio is asymmetric between YES and NO framings of the same market. A
   feature that changes when you relabel the outcome is theoretically
   unsound for this asset.
3. **Non-stationarity.** Polymarket volatility is not stationary: it
   rises as resolution approaches (a Brownian bridge to {0, 1}). A fixed W = 24
   window mixes regimes exactly when they change fastest, and the
   `time_to_resolution_frac` interaction is left for the policy to learn
   from about 32 training markets.
4. **The look-ahead tests are necessary but weak.** Truncation and shock tests
   prove causality of the *code*. They do not rule out *data-level* look-ahead
   in `build_bars` (for example a bar whose trades straddle `end_date`). This is
   unchanged from previous runs and still untested.
5. **Dimensionality and compute cost.** The feature adds a column to a
   32 × 7 window to fit a policy on 32 markets, with no evidence of benefit.
   The extra-feature path also recomputes the full history on every `step()`
   (O(T) per step, O(T²) per episode), which made training **4.1× slower**
   (395 s vs 96 s). On the real dataset (longer markets) that becomes the
   bottleneck.
6. **The A/B is structurally unable to answer the question.** PPO collapses to the flat policy under the raw-dollar,
   all-in reward. Earlier runs reported the same (for example the 2026-12-19 and
   2026-12-21 evaluations). Adding features to an agent that never trades is not a
   feature experiment. Merging on this evidence would be cargo-culting.

**Recommendation:** keep it on this branch as an opt-in registry entry at most.
Do not add it to any default config. The verdict could change only on real
data, with a non-degenerate agent.

## 4. Next steps (from today's results)
1. **Unblock real data first.** Add `huggingface.co` to the environment's network
   allow-list (or pre-stage `data/` in the setup script). Every feature run on
   synthetic data has a ceiling of "noise ≈ 0", and every previous evaluation reached the same limit.
2. **Fix the degenerate agent before adding any more features.** Candidates: a
   log-wealth or position-capped reward, fractional sizing instead of all-in, or
   an entropy floor. Success criterion: a baseline that trades on more than 50 % of
   eval markets.
3. **Make features incremental.** Cache per-market feature series once per
   episode (they are causal, so precomputing is safe) to remove the 4× slowdown.
4. **If NR is revisited on real data:** compute it in logit space, use a
   Garman–Klass or n_trades-corrected range estimator, add the regime IC split by
   `time_to_resolution_frac` tercile, and test it as a gate (an interaction with
   `logit_momentum_z`), not as a standalone column.
5. **Stop the daily routine from producing more logit momentum, flow or VWAP
   variants.** There are already 15+ of them in the registry. Pruning them
   (the 2026-12-21 report already found about 88 % redundancy with RSI for one of them) is the better use of
   a run.
