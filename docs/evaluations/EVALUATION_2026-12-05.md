# EVALUATION — `experiment/feature-eng-2026-12-05` — `logit_vwap_expz`

> **Note (merge on 2026-12-21):** renamed from `logit_vwap_z` to `logit_vwap_expz` because main already registers `logit_vwap_z` (rolling-σ variant in `logit_flow_20261221.py`). The registry-helper fix described below was also made independently on main; main's version was kept.

**Verdict from review: DO NOT MERGE as a production feature.** The leakage-test work and the
registry test fix can be merged on their own. The feature has no evidence of RL benefit yet.

## 1. Context & Overview

New registered transform `polymarket_gym/features/logit_vwap.py::LogitVWAPExpZ` (`name="logit_vwap_expz"`):

```
L_t  = logit(clip(p_t, 1e-4, 1-1e-4))
A_t  = Σ_{i=t-23..t} v_i·L_i / Σ v_i          (equal-weight rolling mean if Σv = 0)
σ_t  = std(ΔL_1..ΔL_t)   via .expanding(min_periods=24)
z_t  = clip((L_t − A_t)/σ_t, −5, 5);  warm-up NaN → ffill → 0
```

Hypothesis: on thin prediction-market books, a price print away from where USD volume traded
is noise and tends to revert. Working in logit space makes deviations near 0/1 comparable to
deviations near 0.5. All statistics are trailing (`rolling` / `expanding`). No global
`.mean()` / `.std()` is used.

Other changes on this branch:
* `tests/test_logit_vwap.py`: 7 tests. Prefix invariance (value at *t* from the full history ==
  value from `history[:t+1]`, every *t*, atol 1e-12); a future-perturbation test; a
  forward-shifted target test (`y_t = L_{t+1} − L_t`; flipping every price after *t* leaves
  `z_t` bit-identical); output contract; neutral warm-up; Gymnasium `check_env` plus
  `obs["window"]` shape on `reset()` and `step()`.
* **Pre-existing bug fixed:** `tests/test_features.py::_fresh_registry` reset
  `features._discovered`, a re-exported copy, not `registry._discovered`. The registry stayed
  empty, so 5 tests failed on `main` and every later registry test in the same session failed
  too. The suite now passes: **52 passed** (it was 40 passed / 5 failed on `main`).
* `scripts/synthetic_sample.py`: offline data generator that matches the schema (see §2).
* `docs/daily_plans/2026-12-05/`: A/B runner, evaluation script, raw JSON results, and the log
  of the 3 debug attempts.

## 2. Metrics

### Data caveat (read first)
The agent proxy blocked the HuggingFace dataset (`403 … no rule or network setting allows this
host`). **No real Polymarket data was used.** I ran training on two synthetic datasets, each
with 30 markets and a chronological 24/6 split by `end_date`, not shuffled:
* `edge`: the printed price is the latent logit plus noise ∝ 1/√(trade USD). **This plants the
  exact microstructure the feature is designed to detect**, so it is a capability check, not
  evidence of alpha.
* `null`: a pure latent martingale with no exploitable structure (negative control).

### Offline information coefficient (eval markets, 1h bars, n=1075, target = next-bar Δlogit)
| dataset | IC(z) | IC(log_return) | IC(raw SMA-24 dev) | partial IC(z \| log_return) | corr(z, SMA dev) | placebo IC(z lagged 1) |
|---|---|---|---|---|---|---|
| edge | **−0.401** | −0.426 | −0.425 | −0.275 | 0.836 | −0.005 |
| null | −0.028 | 0.011 | −0.022 | −0.032 | 0.900 | −0.026 |

### PPO via `scripts/train.py` (SB3 PPO + PyTorch, real pipeline)
40,960 timesteps, 2 envs, seeds {0, 1}. Deterministic out-of-sample rollout on all 6 eval markets.

| run | mean OOS return | per-market returns | mean action switches |
|---|---|---|---|
| edge / base s0 | −33.6% | [+150, −100, −100, −100, +49, −100]% | 0.0 |
| edge / base s1 | −33.6% | same | 0.3 |
| edge / **feat** s0 | 0.0% | all 0 (never trades) | 0.0 |
| edge / **feat** s1 | −33.6% | same as base | 0.0 |
| null / base s0 | 0.0% | all 0 | 0.0 |
| null / base s1 | +6.1% | [0, +36, 0, +0.5, 0, 0]% | 2.3 |
| null / **feat** s0 | −27.3% | buy-and-hold | 0.0 |
| null / **feat** s1 | +10.0% | [+34, +12, +1, +21, +1, −9]% | 20.0 |

I am not reporting Sharpe. Every episode ends in a binary settlement jump (−100% or +100–170%),
so per-step Sharpe is dominated by one observation and is meaningless here. The raw values are
in the JSON file.

**Reading:** both arms collapse to degenerate policies (always flat, or buy-and-hold to
settlement). The only policy that actually trades (null/feat s1, 20 switches) does so on a
dataset with **no** signal, which makes it noise or overfitting. PPO value loss stays at
1e4–1.6e6 throughout, because rewards are unscaled dollar PnL with ±$1000 settlement jumps. The
agent is not learning, and that pre-existing reward-scale problem hides any feature effect.
**Net training gain from `logit_vwap_expz`: none demonstrated.**

## 3. Adversarial Pleading (RCoT — the case against merging)

Working back from catastrophic loss: what market would make this feature lose money?

1. **Informed flow on low volume.** In a news-driven Polymarket regime (court rulings, poll
   drops), the first prints after the news are small, from fast informed traders. They sit far
   from the 24h VWAP, so `z` hits ±5 and says "fade". The policy sells exactly the move that
   carries the information, then holds to settlement and loses 100%. The core assumption that
   low-volume deviations are noise is the opposite of true in the moments that matter most.
2. **It is mostly a relabelled SMA deviation.** corr(z, raw SMA-24 deviation) = 0.84–0.90. On
   the dataset *built to favour VWAP anchoring*, IC(z) = −0.401 is **no better** than
   `log_return`, which is already in the observation (−0.426), or a raw SMA deviation
   (−0.425). The partial IC given `log_return` (−0.275) shows some extra information, but much
   of the signal is the same 1-bar bid-ask-bounce reversal the network can already read from
   the `log_return` column. Adding a collinear column widens the observation space with little
   new information, which is the dimensionality problem at small scale.
3. **Non-stationarity in the expanding σ.** σ_t is an expanding standard deviation from market
   open. Prediction markets have strongly time-varying volatility: quiet for weeks, then
   explosive near resolution. Late in a market's life σ_t is dominated by the quiet early
   regime, so `z` saturates at the clip and loses resolution exactly when trading matters.
   Early on, the 24-bar warm-up returns an uninformative 0. Episodes are 120–240 bars, so 10–20%
   of every episode is blind.
4. **The logit transform blows up near the boundaries.** At p ≈ 0.99, a one-tick move changes
   the logit by ~0.1, while mid-range the same tick changes it by ~0.04. A market drifting to
   resolution at 0.98–0.995 gives large |z| from single-tick prints. ε = 1e-4 does not prevent
   this, it only bounds it.
5. **The evidence is synthetic and self-confirming.** The `edge` data plants volume-dependent
   noise, the mechanism the feature was designed for. A positive IC there shows the code is
   correct, not that alpha exists. The `null` control shows IC ≈ 0, as it should. Nothing here
   touches real Polymarket order flow.
6. **Cost.** `compute()` reprocesses the full episode history every step, O(T) per step and
   O(T²) per episode. Throughput fell from ~16 to ~12 fps under contention and was ~185 fps
   single-threaded for both arms. This is acceptable now but will not scale to 5-minute bars or
   live use.
7. **Reviewer note on existing code (not fixed here, out of scope):** `macd`,
   `bollinger_bands` and `atr` emit columns (`macd_line`, `bb_upper_norm`, `atr_norm`, …) that
   do not match their registry `name`. `spaces._extra_features_block` therefore raises if anyone
   selects them via `--extra-features`. Earlier "tests" of those indicators could not have run
   through the environment.

## 4. Next Steps (based only on today's results)

1. **Fix reward scale before any more feature A/B tests.** Normalise the reward
   (`VecNormalize(norm_reward=True)` or reward = Δpv / initial_cash). Value loss of 1e6 and
   degenerate policies in *both* arms mean no feature can be judged until this is fixed.
2. **Get real data access.** Allow `huggingface.co` in the environment network policy, or
   pre-stage `data/` in the setup script. Re-run the IC table on real markets before any
   further RL spend.
3. **Test for incremental value, not standalone IC.** Next candidate: replace the expanding σ
   with a rolling σ (e.g. 48 bars) and orthogonalise `z` against `log_return`. Merge only if the
   partial IC on real eval markets is |IC| > 0.05 and stable across chronological folds.
4. **Fix the name mismatch in `macd` / `bollinger_bands` / `atr`**, or register one transform
   per emitted column, so those indicators can actually be A/B tested.
5. Use at least 200k timesteps and at least 3 seeds per arm. With 2 seeds × 41k steps, today's
   between-seed variance exceeds any between-arm difference.
