# Evaluation — `experiment/feature-eng-20261219`

**Verdict from the reviewer: DO NOT MERGE the features into the default training
config.** The leakage-test infrastructure, the registry test fix and the two
helper scripts are worth keeping. The features themselves show no edge.

---

## 1. Context & overview

Two new registry features in `polymarket_gym/features/logit_flow.py`. Both are
discovered automatically through `@register`, explicitly subclass the
`FeatureTransform` protocol, and enter the observation through
`EnvConfig.extra_features`. The `window` Box grows from `(32, 7)` to
`(32, 9)`, which `build_observation_space` handles for both `reset()` and
`step()`.

**`logit_trend_z`.** `L_t = ln(p_t/(1-p_t))` is the log-odds of the bar close.

    z_t = clip( (L_t − L_{t−6}) / (rolling_std_24(ΔL)_t · √6 + 1e-6), ±5 )

**`volume_surprise_z`.** `v_t = ln(1 + volume_usd_t)`.

    z_t = clip( (v_t − mean_48(v)_{t−1}) / (std_48(v)_{t−1} + 1e-6), ±5 )

NaN policy: `±inf → NaN → ffill → 0.0`. There is no `bfill` and no global
moments. Each feature class has two runtime `assert`s (no NaN, length
preserved), and the shared `_attach` helper asserts the output shape and that
all values are finite.

**Look-ahead proofs** (`tests/test_logit_flow.py`, 18 tests, all passing):
* Prefix invariance at cuts 5, 40, 150 and 299: values are bit-identical.
* Bars after t are replaced with noise: values up to t are bit-identical.
* Power check: a deliberately leaky `close.shift(-1)` feature **fails**
  prefix invariance, so the test can detect leakage.
* Shifted-target test: |corr(feature_t, r_{t+1})| < 0.05 on independent noise,
  and the leaky variant correlates more strongly.
* Gymnasium integration: the obs-space shape and the `_extra_features_block`
  output are checked.

**Side fix (bug that predates this change):** `tests/test_features.py::_fresh_registry` reset
`_discovered` on the *package* while `discover()` reads it from the
*registry module*. The registry was left empty and 5 tests failed on `main`.
After the fix the full suite passes.

## 2. Metrics

> ⚠️ **All numbers below come from synthetic data.** `huggingface.co` is blocked by
> this environment's network policy (HTTP 403 from the agent proxy), so
> `scripts/build_sample.py` could not run.
> `scripts/make_synthetic_sample_bursty.py` generated 60 log-odds random-walk
> markets with a weak drift toward resolution. These numbers say nothing
> about real Polymarket alpha.

Setup: PPO through `scripts/train.py` (SB3 + PyTorch CPU, real pipeline),
60k timesteps, 2 envs, `n_steps=1024`, seed 0. The split is chronological by
`end_date`: 48 train markets and 12 held-out markets, no shuffling.
`scripts/eval_backtest.py` replays each held-out market once with a
deterministic policy.

| Held-out (12 mkts)  | Baseline (7 feats) | + logit_trend_z, volume_surprise_z | Always-long YES |
|---------------------|-------------------:|-----------------------------------:|----------------:|
| Mean episode return | 0.00 %             | **−34.3 %**                        | +2.8 %          |
| Median return       | 0.00 %             | −5.6 %                             | +29.7 %         |
| Market-level Sharpe | 0.00 (never trades)| **−0.70**                          | 0.03            |
| Per-bar Sharpe      | 0.00               | 0.064                              | 0.078           |
| Hit rate            | 0 %                | 16.7 %                             | 58.3 %          |

Training-time `EvalCallback` (3 eps, deterministic):
* Baseline: −505 → 0 → 0 → 0 → 0 → 0. It collapsed to the flat policy.
* Treatment: 0 → 483 → −128 → −52 → 2776 → 0. Very unstable, with no monotone
  improvement.
* Train-set stochastic `ep_rew_mean` at the end: baseline 3530, treatment 599.
  The gap between this and the held-out result is an overfitting signal for
  both arms.

Feature diagnostics: rank IC against the forward 6-bar log-odds change,
pooled across markets.

| Feature             | IC train | IC held-out |
|---------------------|---------:|------------:|
| logit_trend_z       | −0.026   | −0.008      |
| volume_surprise_z   | −0.005   | −0.021      |
| log_return_momentum | −0.061   | −0.035      |
| rsi                 | +0.074   | +0.067      |

Rank correlation of `logit_trend_z` with `log_return_momentum` is 0.71 (train)
and 0.75 (held-out). With `rsi` it is 0.64.

Debug budget: 1 of 3 attempts used. `tensorboard` was missing; it is in the
`train` extra and was installed.

## 3. Adversarial pleading (Reversing Chain-of-Thought)

*Start from the catastrophe and work backwards. When does this feature lose
the most money?*

1. **The catastrophe: a resolution cliff.** A market sits at p=0.97 and news
   moves it to 0.995. In log-odds that is a jump from +3.5 to +5.3. Rolling σ
   from a quiet run-up is tiny, so `logit_trend_z` pins at +5, the strongest
   possible "momentum" reading. The agent buys YES at 0.995 with up to 0.5¢ of
   upside and 99.5¢ of downside. The logit transform that was meant to *fix*
   boundary heteroskedasticity *amplifies* exactly the moves with the worst
   risk/reward. Nothing in the feature tells the agent where p is, so it
   cannot tell this apart from a 0.40→0.55 move.
2. **Non-stationarity.** σ uses 24 bars. Polymarket volatility is regime-based
   (dead for days, then news spikes). After a spike the denominator stays
   inflated for 24 bars and real follow-through is suppressed. After quiet
   periods the denominator is near zero, and the z-score saturates on noise
   such as a single-trade print in a thin book. The ±5 clip hides how often
   this happens.
3. **Collinearity.** A rank correlation of about 0.7 with
   `log_return_momentum` and 0.64 with `rsi` means the feature is mostly a
   rescaled copy of information the agent can already derive. The raw
   `log_return` column is already in the window. Today's telemetry: IC is
   about 0, and adding it took the policy from "do nothing" to "lose 34%".
4. **Dimensionality.** Each extra column adds 32 inputs to an MLP trained on
   48 markets and 60k steps. The treatment arm's unstable eval curve is
   consistent with the policy fitting noise in the new channels.
5. **Volume surprise is a microstructure artefact.** Zero-volume bars are
   forward-filled, so `log1p(0)=0` drags the rolling mean down, and the first
   trade after a quiet spell gives a large positive z-score with no
   information content. In the synthetic generator, bursts are tied to drift
   by construction, and even there the IC is about 0. Real data will be no kinder.
6. **The evidence is weak in both directions.** One seed, 60k steps, 12
   held-out markets, synthetic data. A −34% mean is driven by a few
   markets (median −5.6%). The honest summary is that this experiment
   **cannot show an edge, and the point estimate is negative.**
7. **Cost.** `apply` recomputes over the whole history at every step. That is
   O(T) per step and O(T²) per episode, and it cost about 20% fps (21 vs
   26) in this run.

## 4. Next steps (from today's telemetry)

1. **Get real data first.** Allow `huggingface.co` in the environment's network
   policy, or pre-stage `data/*.parquet`. Feature-selection runs on synthetic
   data are mostly noise.
2. **Add price-level context instead of more momentum.** Try a `p_t`-aware
   feature, such as distance to the nearest boundary `min(p, 1−p)` or a
   payoff-asymmetry ratio `(1−p)/p`. That addresses failure mode 1 directly
   and is not collinear with the existing set.
3. **Prune before adding.** Ablate `log_return_momentum` and `rsi` (the strongest
   IC, but highly collinear). Fix the `macd` and `bollinger_bands`
   column-name mismatch: their columns (`macd_line`, `bb_upper_norm`, …) are
   rejected by `_extra_features_block`, so they have never been trainable.
4. **Fix the evaluation protocol.** Use at least 3 seeds, at least 200k steps,
   report a confidence interval on the held-out mean, and evaluate the
   `best_model.zip` checkpoint as well as `final_model.zip`. The baseline's
   collapse to flat means the reward (raw PV delta, no risk adjustment) needs
   attention before any feature comparison means much.
5. **Performance:** cache feature series per episode, or compute them
   incrementally, so that adding features does not cost O(T²).

## Reproduce

```bash
pip install -e '.[dev,train]'
python scripts/make_synthetic_sample_bursty.py --out data/
python scripts/train.py --data-dir data --total-timesteps 60000 --n-envs 2 --n-steps 1024 \
  --eval-freq 10000 --checkpoint-freq 1000000 --viz-every-n-episodes 100000 --seed 0 \
  --out-dir runs/treatment --extra-features logit_trend_z volume_surprise_z
python scripts/eval_backtest.py --model runs/treatment/final_model.zip \
  --extra-features logit_trend_z volume_surprise_z --out-json runs/treatment/backtest.json
```
Raw backtest JSON: `docs/daily_plans/results_20261219/`.
