# Evaluation — `experiment/feature-eng-20261220`: `logit_vwap_pressure`

**Verdict:** do not merge the feature into the default observation set. The
look-ahead tests and the pipeline fixes are worth keeping. There is no evidence
that the feature helps the agent, and some evidence that it hurts.

## 1. Context & overview

**Feature:** `polymarket_gym/features/logit_vwap_pressure.py`. It is registered
through the existing `register()` registry, and the column name equals the
registry name, so `--extra-features logit_vwap_pressure` works.

For bar *t* (ε = 1e-4, W = 48, min_periods = 8):

```
vwap_t = volume_usd_t / volume_tokens_t              (NaN if volume_tokens_t == 0)
d_t    = logit(clip(close_t)) − logit(clip(vwap_t))  (0 if no trades: no pressure, NOT ffilled)
z_t    = (d_t − rollmean_W(d)_t) / rollstd_W(d)_t     (trailing window only)
out_t  = clip(ffill(z_t).fillna(0), −5, 5)            (warm-up / zero-variance → last value → 0)
```

**Hypothesis:** if a bar closes above its VWAP, aggressive buying came late in
the bar. On thin prediction-market order books, informed order flow tends to
persist, so the price should keep moving the same way. Computing the gap in logit
space makes a move at p = 0.5 comparable to one at p = 0.97.

**Novelty against history:** all six existing features (`sma_close`,
`log_return_momentum`, `rsi`, `macd`, `bollinger_bands`, `atr`) are linear or
log transforms of the price path. This is the first feature that crosses
`volume_usd` with `volume_tokens`, and the first in logit space.

**Other changes on this branch:**
- `tests/test_features.py::_fresh_registry`: **existing bug fixed.** On `main` it
  reset `features._discovered`, but the flag lives in `registry._discovered`. The
  registry therefore stayed empty, and 5 tests failed on `main` depending on test
  order. All 57 tests now pass.
- `scripts/make_synthetic_sample.py`: a synthetic market generator with a fixed
  seed that writes data in the `MarketLoader` schema. It is a fallback because
  this sandbox's network policy blocks HuggingFace (403 from the proxy).
- `scripts/ab_eval.py`: runs the policy deterministically on held-out markets and
  reports return, per-episode Sharpe, trade count, and the feature's rank IC on
  the training split.

## 2. Validation

### 2.1 Look-ahead and correctness tests (`tests/test_logit_vwap_pressure.py`, 12 tests, all pass)
- **Truncation invariance** at t ∈ {5, 40, 120, 250}: the value at bar t is
  bit-identical whether it is computed from history up to t or from the full
  history.
- **Future shock:** overwriting every bar from t = 150 onward leaves every value
  before 150 bit-identical, while values after 150 change.
- **Shifted target:** adding a next-bar return column (`shift(-1)`) leaves the
  feature bit-identical, and the feature's correlation with that target on the
  test data stays below 0.3.
- **Imputation:** bars with no volume give a raw gap of exactly 0. The warm-up
  z-score is 0. There are no NaN or inf values, the output is float32, and
  |value| ≤ 5.
- **Gymnasium API:** `check_env` passes. `reset()` and `step()` return windows of
  shape `(lookback, N_WINDOW_FEATURES + 1)` that the observation space contains.
- The feature class contains 4 runtime `assert`s. Its functions are each 60 lines
  or shorter and have no loops or recursion. `ruff` reports no warnings on any
  file I touched.

### 2.2 Training (`scripts/train.py`: real SB3 PPO on PyTorch 2.16 CPU)
**Setup:** 40 synthetic markets (70,236 trades) with a driftless logit random
walk bridged to the resolved outcome. No signal was planted for this feature. The
markets are split in time order by `end_date`: 32 for training and the latest 8
for evaluation, with no shuffling. Each run used 40,960 timesteps, 2 envs,
`n_steps` = 1024, fees of 10 bps, and seeds 0 and 1.

| Arm | Seed | EvalCallback reward @40k | OOS mean return | OOS median return | Mean episode Sharpe | Mean trades / episode |
|---|---|---|---|---|---|---|
| baseline | 0 | 0.00 ± 0.00 | 0.00 % | 0.00 % | 0.00 | 1.0 (stays flat) |
| baseline | 1 | 348.9 ± 452.7 | **−9.8 %** | −23.8 % | −0.32 | 2.4 |
| +logit_vwap_pressure | 0 | 0.00 ± 0.00 | 0.00 % | 0.00 % | 0.00 | 1.0 (stays flat) |
| +logit_vwap_pressure | 1 | −18.9 ± 556.5 | **−32.7 %** | −73.1 % | −0.25 | 12.0 |

**Feature IC (training markets, Spearman, feature against next-bar logit
return): −0.339.**

**Telemetry:**
1. Seed 0 collapsed to never trading in both arms, so the comparison carries no
   information for that seed.
2. In seed 1, the feature arm traded 5× as often, and its mean return was about
   23 percentage points worse. Its Sharpe was slightly less negative only because
   its variance was higher.
3. With n = 8 evaluation markets and 2 seeds, **none of these differences are
   statistically meaningful.** The run proves that the pipeline works, not that
   the feature has alpha.
4. Throughput: about 950 steps/s for the baseline against about 150 steps/s with
   the feature. The feature recomputes over the whole history on every `step()`,
   which costs O(T) per step and O(T²) per episode.

## 3. Adversarial review (reasoning backwards from catastrophic loss)

*As the reviewer:* start from the loss and work back to the assumption that
caused it.

**Catastrophic loss:** the agent churns, buys after every bar that "closed
strong", and bleeds fees and slippage until it settles on the wrong side.
→ **What would cause that?** A feature with strong in-sample IC that cannot be
traded.
→ **That is exactly what this run shows.** The IC is −0.34, a large negative
value, the *opposite* sign of the momentum hypothesis. On this data, the gap
between close and VWAP measures *noise in the last print*. `close` is one noisy
trade and VWAP averages that noise away. The next bar reverts the noise, which is
the textbook bid-ask bounce. A causal, leak-free feature can still carry a
mechanically huge IC this way. The simulated venue fills at `next_bar.open`,
which is itself a noisy print, so that reversion cannot be collected. The policy
picks up the strong signal, trades on it 12 times per episode, and loses 33 %.
On real Polymarket order books the same bounce exists across a 1–3¢ spread,
which is worse.

**Other reasons to reject:**
1. **Non-stationarity:** near resolution (p → 0 or 1), logit amplifies tiny price
   differences. A single 0.999 print against a VWAP of 0.995 gives d ≈ 1.6. Clipping
   to ±5 bounds the value but not the regime shift. The 48-bar rolling
   standardisation also collapses when a market goes quiet before resolution:
   variance falls toward 0, and the forward-fill then *freezes* the last z-score
   across idle bars, which is stale information shown as current.
2. **Units assumption:** `volume_usd / volume_tokens` is a YES-price VWAP only if
   every trade in `quant.parquet` is quoted in YES-token units. If NO-side fills
   are mixed in with `price` already mapped to YES but `usd_amount` not mapped,
   VWAP sits near 1 − p and the feature flips sign. This is unverified because
   the real data could not be downloaded.
3. **Collinearity:** the z-score shares its `close_t` term with the built-in
   `log_return` channel. It is also close to a lagged copy of the
   `log_return_momentum`/`rsi` short-horizon reversal component. Its extra
   information over `log_return` + `hl_range` is untested.
4. **Dimensionality:** the CNN/MLP input grows by 32 values (lookback × 1) for a
   signal that, on this evidence, is mostly noise. With 32 training markets the
   policy is already sample-starved; seed 0 collapsed in both arms.
5. **Cost:** recomputing over the full history makes each step O(T). On markets
   with several thousand bars this will dominate rollout time.
6. **Synthetic data:** every number above comes from a generator I wrote. It
   produces the bid-ask-bounce structure by construction through independent
   per-trade jitter, so neither the IC nor the PPO result transfers to real
   markets.

## 4. Next steps
1. **Get real data.** Allow `huggingface.co` in the environment's network policy,
   or pre-stage `data/*.parquet`, then repeat the A/B on ≥ 200 markets with ≥ 5
   seeds and report confidence intervals.
2. **Remove the bounce before testing for momentum:** replace `close` with a
   robust end-of-bar price (for example, VWAP of the last k trades), or define
   d_t against the *previous* bar's VWAP. Then check whether the IC changes sign
   to the hypothesised positive value. If it stays negative, change the
   hypothesis to mean reversion and test only with fills that account for the
   spread.
3. **Make features incremental:** cache the rolling state per episode so each
   `step()` costs O(1), and add a perf regression test.
4. **Fix the registry or name mismatch** for `macd`, `bollinger_bands`, and `atr`.
   Their output columns ≠ `name`, so `spaces._extra_features_block` rejects them
   and they cannot be selected today.
5. Add an **orthogonality gate** to `ab_eval.py`: compute partial IC after
   regressing out `log_return_t` before a feature is allowed into an A/B run.
