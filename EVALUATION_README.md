# Evaluation — experiment/feature-eng-20261215

**Verdict (reviewer): do not merge the features into the default training config.**
The leakage tests and the test-helper fix are worth keeping. The features themselves
showed **no out-of-sample edge**: every arm, treatment included, collapsed to a
"never trade" policy.

## 1. Context & overview

Two new registry features in `polymarket_gym/features/logit_space.py`, both computed on
log-odds `L_t = logit(clip(close, 1e-3, 1-1e-3))` rather than on raw price:

| feature | formula | range | warm-up |
|---|---|---|---|
| `logit_momentum_z` | `(L_t − L_{t−8}) / (σ_t·√8)`, `σ_t = sqrt(expanding_mean(ΔL²))` (min_periods = 8) | clipped to [−5, 5] | NaN → ffill → 0 |
| `logit_efficiency_ratio` | `(L_t − L_{t−16}) / Σ_{16}|ΔL|` (signed Kaufman ER) | [−1, 1] | NaN / flat → ffill → 0 |

The idea: news in a binary market moves the price in runs of same-sign steps, and
log-odds removes the squeeze near 0 and 1. No statistic is computed over the whole
sample; only expanding and rolling windows over `history_df` are used.

Other changes in this branch:
* `tests/test_logit_features.py` adds 13 tests: prefix invariance, a check that
  changing future bars leaves earlier values unchanged, a shifted-target test with a
  deliberately leaky `shift(-1)` control (the test must tell the two apart),
  imputation, ER at its ±1 extremes, and a `check_env` integration.
* **Pre-existing bug fixed:** `tests/test_features.py::_fresh_registry` reset a dead
  `features._discovered` flag and removed `registry` from `sys.modules`. That left the
  registry permanently empty, so **5/6 tests in `test_features.py` failed on `main`**.
  The full suite now passes: 55/55.
* `scripts/make_synthetic_data.py` builds a synthetic dataset in the real schema,
  because the Hugging Face dataset host is blocked by this sandbox's network policy.
  `scripts/oos_eval.py` runs a deterministic evaluation on the chronologically held-out
  markets.

## 2. Metrics

Setup: 60 synthetic markets with staggered end dates, chronological split (newest 12 =
eval), PPO via `scripts/train.py` (SB3 2.9.2 / torch 2.15 CPU), 60k timesteps,
n_envs = 1, n_steps = 1024, seeds 0 and 1. Fees are 10 bps and fills happen at the next
bar's open.

| arm | seed | final train `ep_rew_mean` (USD) | EvalCallback mean reward @20k / 40k / 60k | OOS mean return | OOS Sharpe | OOS trades / market |
|---|---|---|---|---|---|---|
| baseline | 0 | −23.2 | 0 / 0 / 0 | 0.0% | 0.00 | 0 |
| baseline | 1 | −54.9 | 0 / 0 / 0 | 0.0% | 0.00 | 0 |
| + logit features | 0 | −365 | **+1808** / +46 / 0 | 0.0% | 0.00 | 0 |
| + logit features | 1 | −60.4 | 0 / 0 / 0 | 0.0% | 0.00 | 0 |

How to read this:
* **All four final policies are degenerate.** On every held-out market the
  deterministic action is "hold cash". Sharpe and returns are therefore exactly 0, so
  this experiment says nothing about the features' trading value.
* Treatment seed 0 earned +1808 USD per episode at 20k steps (3 eval episodes, starting
  bankroll 1000 USD). With n = 3 and n_seeds = 1 that is anecdote, not evidence, and it
  decayed to 0 by 60k.
* The treatment kept more policy entropy (final entropy −0.99 / −0.74, against
  −0.24 / −0.63 for baseline). It was slower to collapse, not better.
* Feature quality, measured outside RL on synthetic hourly bars (n = 10,116, Spearman
  correlation with the next 8 bars' log-odds move): `logit_momentum_z` 0.547,
  `logit_efficiency_ratio` 0.493, existing `rsi` 0.532, existing `log_return_momentum`
  0.456. **This forward correlation exists because the generator plants a drift after a
  "news" time.** It shows the pipeline can see the signal; it does not show that real
  Polymarket data has one.
* Speed: each pandas feature costs about **2.6 ms per observation**, against 0.04 ms for
  the base window, so the treatment trained about 6× slower. The cause is
  `_history_to_df` plus `apply_features` copying the full history every step, which
  makes an episode O(T²). The cost sits in the framework, not in this feature.

## 3. Adversarial pleading (reverse chain-of-thought)

*Start from a catastrophic loss and work back to the market conditions that cause it.*

1. **Loss scenario: buying the top of a resolved-in-all-but-name market.** Once a market
   is effectively decided (p ≈ 0.97 with no further news), small ticks in log-odds space
   become large: one tick from 0.97 to 0.98 is ΔL ≈ 0.42. The expanding σ_t was learned
   during the noisy mid-life, so the z-score saturates at +5 and ER reads close to +1.
   The agent buys at 0.98 with its whole bankroll, a 2% maximum upside against a 98%
   tail risk. Log-odds amplifies the very region where the payoff is worst. **This is
   the strongest reason not to merge.**
2. **Non-stationarity.** σ_t is an expanding average over the market's whole life. In
   a market that sat flat for weeks and then reacts to news, σ_t is anchored low, so
   every post-news move maxes out the z-score. That holds for days, while the
   information is already in the price. An expanding normaliser responds slowly in
   exactly the regime this feature is meant for.
3. **Collinearity / dimensionality.** Spearman correlation between `logit_momentum_z`
   and existing `rsi` is 0.83, and with `log_return_momentum` 0.81. On the planted data,
   RSI alone almost matches its forward correlation (0.532 vs 0.547). Adding two highly
   correlated columns to a 32-row × 7-column window adds 64 inputs, mostly redundant,
   to a policy trained on 48 markets: more parameters, the same information, more room
   to overfit.
4. **Tick-size artefacts.** Real Polymarket prices move in 0.001–0.01 ticks. In
   illiquid hours `close` repeats exactly, the ER path length goes to 0, and the value
   becomes undefined. It is then forward-filled, so a stale ER of ±1 can persist across
   a quiet night and look like a strong trend.
5. **Evidence quality.** n_seeds = 2, synthetic data with the signal planted by the
   generator, 12 eval markets, and degenerate final policies. No claimed edge survives
   this.
6. **Hidden system risk:** the RL setup itself is the bottleneck. Raw-dollar rewards
   (value loss up to 1.45e4), all-in position sizing, and next-bar-open fills plus fees
   make "never trade" the safest local optimum. No observation feature can fix that.

## 4. Next steps (from today's telemetry)

1. **Fix reward and policy collapse before adding more features.** Normalise reward
   (log-return of PV, or `VecNormalize(norm_reward=True)`), and check value loss and
   entropy again. All four arms ended at 0 trades, so feature A/B tests are uninformative
   until this is fixed.
2. **Fix the three broken legacy features.** `macd`, `bollinger_bands` and `atr`
   register names that differ from the columns they emit (`macd_line`, `bb_upper_norm`,
   `atr_norm`, …). Verified: `EnvConfig(extra_features=("macd",))` raises
   `ValueError: feature pipeline did not produce expected columns`.
3. **Speed up observation building.** Cache the history DataFrame and compute features
   incrementally, or compute them once per episode on the full bar frame, then slice,
   with the prefix-invariance test as the guard. That removes the O(T²) per-episode
   cost and the 6× slowdown.
4. If the logit features are revisited: swap the expanding σ for a rolling or EWM σ
   (fixes point 2), add a distance-to-boundary feature `min(p, 1−p)` so the policy can
   discount saturated z-scores (fixes point 1), and test on the real HF sample. Keep
   only one of {`logit_momentum_z`, `rsi`}, chosen by ablation.

Reproduce:
```bash
python scripts/make_synthetic_data.py --out data_synth
python scripts/train.py --data-dir data_synth --total-timesteps 60000 --n-envs 1 --n-steps 1024 \
  --batch-size 128 --eval-freq 20000 --seed 0 --out-dir runs/logit_s0 \
  --extra-features logit_momentum_z logit_efficiency_ratio
python scripts/oos_eval.py --model runs/logit_s0/final_model.zip --data-dir data_synth \
  --extra-features logit_momentum_z logit_efficiency_ratio --out runs/logit_s0/oos.json
```
