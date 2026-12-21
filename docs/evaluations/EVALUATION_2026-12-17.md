# Evaluation — `experiment/feature-eng-20261217`

**Verdict from the reviewer: do not merge into the default observation set yet.**
The code is correct and provably causal. The evidence that the features help is
not there: it comes from synthetic data, 2 seeds and 12 held-out markets.

## 1. Context & overview

Two new registered `FeatureTransform`s are in `polymarket_gym/features/logit_flow.py`.
Both are opt-in through `EnvConfig.extra_features`, so the default env does not change.

With `ℓ_t = logit(clip(close_t, 1e-6, 1-1e-6))`, `U` = USD volume and `Q` = token volume:

| Feature | Formula | Params |
|---|---|---|
| `logit_vwap_gap` | `Zexp( ℓ_t − logit(ΣU/ΣQ over last w bars) )` | w=24, min_periods=8 |
| `volume_confirmed_logit_mom` | `Zexp( (ℓ_t − ℓ_{t−k}) · ln(1 + U_t / mean(U_{t−w+1..t})) )` | k=6, w=24, min_periods=8 |

`Zexp` is a causal expanding z-score: `(x_t − expanding_mean_t) / expanding_std_t`.
It is clipped to ±5. Warm-up bars and bars with degenerate std are imputed as 0.

* **Imputation:** VWAP on zero-volume bars is forward-filled, then falls back to close.
  Window alignment is forward-filled, then zero-filled. Nothing is back-filled.
* **Assertions:** each class asserts it has no NaNs and its length matches history.
  `_to_window` also asserts the output shape and that all values are finite.
* **Leakage proofs** (`tests/test_logit_flow.py`), run for each feature:
  * Prefix invariance: the value at t is the same with or without later bars.
  * Future poisoning: setting every bar after t to `close=0.999` and `vol=1e9` leaves bars ≤ t unchanged.
  * Shifted-target test: on a 20k-bar random walk, |corr(feature_t, ret_{t+1})| < 0.05. A leaky control built from ret_{t+1} gives ρ > 0.5, which shows the test can detect leakage.
* **Pre-existing bug fixed:** the `_fresh_registry` helper in `tests/test_features.py` evicted
  `registry` from `sys.modules`. That split the registry into two dicts and caused 5 failing tests.
  The suite now passes 55/55, and ruff reports no issues on the touched files.

## 2. Metrics

**Data caveat (critical):** the network policy blocks `huggingface.co`, so the real Polymarket
dataset could not be loaded. All training used `scripts/make_synthetic_data.py`:
* 60 markets, 6 days each, hourly bars.
* Mid-prices follow a logit Brownian bridge to the outcome.
* Trades carry 0.4¢ of noise.
* Volume is independent of price, so no informed flow was planted.

Training setup:
* Pipeline: `scripts/train.py`, which runs SB3 PPO on PyTorch with `MultiInputPolicy` and the `PolicyFeatures` extractor.
* Budget: 30k timesteps, 4 envs, `n_steps=512`.
* Split: chronological, with the latest 20% of markets (12) held out. Nothing was shuffled.
* Backtest: `scripts/backtest_eval.py`, one deterministic episode per held-out market.

| Run | Mean total return | Std | Mean per-step Sharpe | EvalCallback mean reward @10k/20k/30k |
|---|---|---|---|---|
| base, seed 0 | 0.0% | 0.0 | 0.000 *(collapsed to never-trade)* | 0 / 0 / 0 |
| base, seed 1 | +8.0% | 40.0% | 0.026 | −424 / −155 / −33 |
| +features, seed 0 | +4.1% | 30.5% | 0.033 | 0 / −621 / +59 |
| +features, seed 1 | −7.9% | 55.5% | 0.046 | −424 / −511 / +59 |
| **base (avg)** | **+4.0%** | | **0.013** | |
| **+features (avg)** | **−1.9%** | | **0.039** | |

Offline diagnostics on 8,580 pooled synthetic bars:
* **IC** (Pearson vs. next-bar logit return):
  * `logit_vwap_gap`: −0.082
  * `volume_confirmed_logit_mom`: −0.098
  * `log_return_momentum`: −0.128
  * `macd_line`: −0.177
* **Collinearity:**
  * ρ(`logit_vwap_gap`, `rsi`) = 0.75
  * ρ(`logit_vwap_gap`, `volume_confirmed_logit_mom`) = 0.70
  * ρ(new features, `log_return_momentum`) ≈ 0.55

Per-step Sharpe is higher with the features, but mean return is lower. With n = 2 seeds × 12 markets
and return std of 30–55%, neither difference is statistically distinguishable from zero.
The debugging budget was 0/3 used. The one relaunch was a performance fix (torch thread
contention), not an error.

## 3. Adversarial pleading (reviewer persona, RCoT)

*Work backward from the failure. What market makes these features lose money catastrophically?*

1. **Disaster regime: wash and incentive volume.** Suppose volume spikes are caused by liquidity
   rewards, airdrop farming or wash trading rather than information. The volume multiplier then
   amplifies pure noise moves, and the policy chases them. Polymarket has had incentive programs.
   `volume_confirmed_logit_mom` has no defence against this. The synthetic data could not test it,
   because volume there is independent of price by construction.
2. **The IC is a microstructure artefact.** Every trend feature, old and new, has negative IC.
   The cause is bid–ask bounce: `close` is the last trade, which is noisy. So `logit_vwap_gap`
   mostly measures "where the last print sits relative to the spread". The policy can learn to fade
   it on simulated fills, which assume execution at the next bar's open. That edge disappears once
   real spread and fees are paid.
3. **Non-stationarity of the expanding z-score.** The expanding stats never forget.
   * Late in a market, as price heads toward 0 or 1, logit volatility explodes. Early-episode stats
     then make every late bar look like a ±5σ event, saturating the clip.
   * Settlement is exactly where P&L is decided, so the features are least informative where it matters most.
   * A rolling z-score or a decay (EWM) variant would adapt. Expanding was used to follow the brief literally.
4. **Collinearity and dimensionality.** The window block goes from 7×32 to 9×32 inputs. The new
   columns are 0.70 correlated with each other and 0.75 with RSI. PPO with 30k samples cannot
   separate them. More inputs mean more variance in the policy, and that matches the higher return
   std of the +features runs (55% vs 40%).
5. **Tail risk is visible already.** Feature seed 1 lost 100% of capital on two held-out markets
   (`syn-0054`, `syn-0058`). It went all-in on YES and held through a NO resolution. The features
   do nothing about the binary settlement jump, which is the dominant risk in this environment.
6. **Logit clipping.** With ε = 1e-6, a print at 0.999999 maps to ℓ ≈ 13.8, while 0.99 maps to ℓ ≈ 4.6.
   A single dust trade near the bounds can dominate the expanding std for the rest of the episode.
7. **Compute.** Each `step()` recomputes features over the full history, which is O(T²) per episode.
   Feature runs were about 2× slower. On real markets with thousands of bars, this will dominate wall-clock time.
8. **Evaluation weakness.** Per-step Sharpe is computed on a mix of mark-to-market and settlement
   steps and is not annualised. There are 12 markets and 2 seeds, with no confidence intervals and
   no buy-and-hold or flat benchmark. One baseline seed collapsed to never trading, so the
   "baseline" average is half a no-op.

**Argument against merging:** there is no evidence of alpha. The only positive signal, per-step
Sharpe, comes from synthetic data with an n too small to support a conclusion. And on the
dimension that matters for binary markets, terminal-settlement risk, the features make the
policy's tail worse.

**Argument for keeping the code** (opt-in, not default): the implementation is clean, causal, tested
and registry-isolated. It is a reasonable building block once real data is available.

## 4. Next steps (based on today's telemetry)

1. **Unblock real data.** Allow `huggingface.co` in the environment's network policy, or pre-stage
   `data/*.parquet`. Every conclusion above is blocked on this.
2. **Replace `close` with a robust mark** (bar VWAP or median trade price) as the base input. This
   tests point 2, the bounce artefact. Re-measure IC after the change.
3. **Ablate the normaliser:** expanding vs. rolling(48) vs. EWM(halflife=24) z-score. Watch the
   saturation rate at ±5 over the last 20% of each episode.
4. **Drop one of the pair** (ρ = 0.70). Keep `volume_confirmed_logit_mom`, which is less collinear
   with RSI, and prune RSI from any configuration that uses it.
5. **Evaluation rigor:** at least 5 seeds, at least 100k timesteps, bootstrap CIs over markets, and
   flat and buy-and-hold benchmarks. Scale the reward by `initial_cash`: value loss is about 3e4, a
   pre-existing issue that slows PPO down.
6. **Incremental feature computation:** cache rolling and expanding state per episode to remove the
   O(T²) per-step cost.
