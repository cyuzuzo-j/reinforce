# Evaluation — `experiment/feature-eng-20261212`

**Verdict from the reviewer: do not merge into the default observation set.** The
code is correct and causal, so merge it only as an *opt-in* registry feature
(that is already how it works: `--extra-features`). Today's run gives no evidence
of alpha (details below).

## 1. Context & overview

Two new `FeatureTransform`s in `polymarket_gym/features/microstructure.py`,
auto-registered with `@register` and opted in via `EnvConfig.extra_features`
(the observation `window` Box grows from 7 to 9 columns; `reset()`/`step()` are
unchanged and pass `gymnasium.utils.env_checker.check_env`).

Let `p_t` be the close, `V_t` the USD volume, `ℓ_t = ln(p_t/(1−p_t))` and `r_t = ℓ_t − ℓ_{t−1}`.

| feature | formula | params |
|---|---|---|
| `logit_vw_momentum` | `clip( (Σ_W r_i V_i / Σ_W V_i) / std_S(r), ±5 )` | W=12, S=48 |
| `amihud_illiq_z` | `L_t = ln(1 + 1e4·mean_W(|r_i|/(V_i+1)))`, `clip( (L_t − μ^{exp}_{t−1}) / σ^{exp}_{t−1}, ±5 )` | W=24 |

* The features use only `.rolling()` / `.expanding()`, and the expanding normaliser is shifted by one bar. No global mean or std is used anywhere.
* Missing values are filled by carrying the last value forward (`ffill`), then the warm-up rows are set to `0.0`, the neutral value. The code comments explain why.
* Each `apply()` asserts the output shape, that every value is finite, and that values stay inside the clip bounds.
* Tests (`tests/test_microstructure_features.py`, 17 tests):
  * Prefix invariance at 8 cut points.
  * A forward-shifted target `y_t = r_{t+1}`: every bar after `t` is corrupted (the test asserts the target really changed) and the features at or before `t` must stay bit-identical.
  * The lookback window gives the same values as the full-history calculation.
  * A constant price gives a neutral (zero) output.
  * Logit-space symmetry.
  * `check_env` passes with the features enabled.
* Prerequisite fix: `tests/test_features.py::_fresh_registry` reset `features._discovered` (the package) instead of `registry._discovered`, which emptied the registry. Because of this, **4 tests were already failing on `main`**. The full suite is now 62/62 passing, and `ruff` reports nothing on the touched files.

## 2. Metrics

### Data caveat (read first)
The sandbox network policy blocks `huggingface.co`, so `scripts/build_sample.py`
fails with a proxy 403. All training used **synthetic** data from the new
`scripts/make_synthetic_sample.py`:

* 40 markets, 240 h each, with start dates staggered by 3 days.
* Prices follow a latent log-odds random walk with jumps, pulled toward the resolution.
* Volume rises with the size of each shock.
* **No volume-conditional reversal was planted**, so the hypothesis gets no help from the data.

These numbers test the pipeline and how learnable the setup is. They say nothing about real Polymarket alpha.

### Setup
* `scripts/train.py` runs SB3 PPO with the `MultiInputPolicy` and the Conv1d extractor on PyTorch CPU.
* Split: `chronological_split` with markets sorted by `end_date` → the first 32 train, the latest 8 are held out. There is no shuffling.
* 30k timesteps, 4 envs, `n_steps=512`, seeds {0, 1}, `OMP_NUM_THREADS=1`.
* Baseline: no extra features. Treatment: `--extra-features logit_vw_momentum amihud_illiq_z`.
* Debugging attempts used: **0/3**. One profiling pass was a false alarm about slowness, and no code changed. The first launch ran at 17–32 fps because of torch thread oversubscription. Restarting with `OMP_NUM_THREADS=1` brought it to ~116 fps.

### Held-out evaluation (8 latest markets, deterministic policy, 1 episode each)

| run | checkpoint | mean episode return | episode Sharpe | hourly Sharpe (ann.) | trades |
|---|---|---|---|---|---|
| base s0 | best / final | 0.0 % / 0.0 % | 0 / 0 | 0 / 0 | 0 / 0 |
| base s1 | best / final | 0.0 % / 0.0 % | 0 / 0 | 0 / 0 | 0 / 0 |
| feat s0 | best / final | 0.0 % / **−3.05 %** | 0 / −0.54 | 0 / −2.50 | 0 / 6 |
| feat s1 | best / final | **+72.3 %** / 0.0 % | 0.39 / 0 | −0.40 / 0 | 8 / 0 |

`EvalCallback` mean reward at timesteps 8k/16k/24k: base_s0 `[0, −293, 0]`,
base_s1 `[0, 0, 0]`, feat_s0 `[0, −15, −22]`, feat_s1 `[0, +1067, 0]`.

Training episodes (stochastic policy, 144 per run), mean reward of the first 50 → the last 50:
base_s0 −435 → −363, base_s1 −298 → −408, feat_s0 −418 → −350, feat_s1 −232 → −207 (initial cash is 1 000).

### Single-feature diagnostic
Spearman correlations on 10 synthetic markets, after the 48-bar warm-up:

* **Rank IC with the next-bar logit return:** `logit_vw_momentum` 0.01, `amihud_illiq_z` −0.02. For comparison, the existing `rv` is −0.10 and `atr_norm` is −0.09.
* **Collinearity:** `logit_vw_momentum` and `rsi` 0.81; `logit_vw_momentum` and `log_return_momentum` 0.53. `amihud_illiq_z` is close to orthogonal to everything (|ρ| ≤ 0.11).

### Cost
* Env step: **0.07 ms → 7.5 ms** (about 100×), because the features recompute rolling and expanding statistics over the whole history on every step.
* End-to-end PPO throughput fell less than this, because PPO updates dominate it.

## 3. Adversarial pleading (the case against merging)

*Reversing chain of thought: assume the feature causes a catastrophic loss, then work backwards to the market that produces it.*

1. **The headline +72 % is an artefact.**
   * It comes from feat_s1's *best* checkpoint. `EvalCallback` picks that checkpoint **using the same 8 held-out markets** it is then scored on. That is selection on the test set.
   * The same seed's *final* model trades zero times.
   * The hourly Sharpe is negative (−0.40) while the episode return is positive. So the PnL comes from a few long positions held to the binary settlement jump, not from repeated signal-driven trades. With n = 8 binary outcomes, one lucky "YES" decides the mean.
   * Two seeds, 30k steps and no confidence intervals cannot back any claim of improvement. **Conclusion: no evidence of edge.**
2. **The policies collapse to "do nothing."**
   * 5 of 8 held-out checkpoints never trade.
   * Training rewards are deeply negative and barely improving, in both arms.
   * The bottleneck is the reward and action design (all-in/all-out, 10 bps fee, raw-dollar PnL reward with variance dominated by settlement). Features cannot fix that, so adding features now measures noise.
3. **Collinearity.**
   * `logit_vw_momentum` has ρ = 0.81 with `rsi`. With the existing momentum features in place, it adds little new information but does add parameters to the conv kernel.
   * PPO on about 150 episodes is already overfitting-prone, and a dimensionality increase with no new information is a pure loss.
4. **When it would lose money.**
   * Imagine a market where informed flow trades *against* the visible tape: whales unwinding into retail momentum, or wash trading to farm airdrops, which is common on Polymarket.
   * Then high-volume up-moves are *exactly* the ones that revert. A policy trained on a period with genuine informed flow would buy the top of every wash-traded pump.
   * Volume-weighting gives the most weight to the least trustworthy bars.
5. **Non-stationarity.**
   * The `amihud_illiq_z` normaliser is an expanding window from market inception. Polymarket liquidity is extremely non-stationary: a market grows from near-zero to peak volume near the event, then collapses after news.
   * Early-life statistics will dominate μ and σ for a long time, so the z-score will sit at −5 (clipped) for most of the high-volume phase and stop carrying information exactly when it matters.
   * A rolling normaliser or EW-decayed stats would be more honest. They were not tested today.
6. **Boundary pathologies.**
   * The price is clipped to [1e-6, 1−1e-6] before the logit, so the logit spans ±13.8. A bar that jumps from 0.001 to 1e-6 produces a logit return of about −6.9 and dominates any 12-bar volume-weighted sum.
   * The ±5 clip on the output hides the problem rather than fixing it.
   * Near resolution, every logit-return feature becomes heavy-tailed.
7. **Engineering cost.**
   * Every step does O(history) pandas work, which is the 100× step slowdown above.
   * At 1-minute bars or with long-lived markets this becomes the training bottleneck. A merge should require an incremental (O(1)-per-step) implementation.
8. **Synthetic validation.**
   * The data generator was written by the same author as the feature. Anything learned on it is not evidence.
   * The IC of the new features is about 0 on that data. That is expected, and it confirms only that nothing leaks.

**Recommendation:**
* Keep the module as opt-in. The leakage-proof test harness and the registry-reset fix are worth merging on their own.
* Do **not** add either feature to any default configuration until a real-data, multi-seed result with a proper validation/test split exists.

## 4. Next steps (based on today's telemetry)

1. **Fix the data access first.** Allow `huggingface.co` in the environment network policy, or pre-stage `data/*.parquet`. Every downstream conclusion depends on it.
2. **Separate the evaluation splits.** Today `EvalCallback` both selects the checkpoint and reports its score on the same markets. Use a 3-way chronological split (train / val for checkpoint selection / test for reporting), for example by adding a `test_frac` to `chronological_split`.
3. **Treat policy collapse before adding features:**
   * Scale rewards (log-return of portfolio value instead of raw dollars).
   * Add an entropy schedule.
   * Use ≥200k steps and ≥5 seeds, and report mean ± CI.
4. **Prune collinear inputs.** Run the same IC and collinearity table on real data, and drop `rsi` or `logit_vw_momentum` (ρ 0.81).
5. **Try a non-stationary normaliser.** Replace the expanding normaliser in `amihud_illiq_z` with `rolling(168)` or an EWM-decayed one, and compare the share of clipped values.
6. **Make the features incremental.** Cache per-episode state so the per-step cost becomes O(1).

## Reproduce

> **Archived 2026-12-21.** When this run was merged with `main`, `scripts/make_synthetic_sample.py` was
> replaced by the version from later runs. The numbers above were produced by the
> generator at commit `43982b7`. Use `git show 43982b7:scripts/make_synthetic_sample.py`
> to reproduce them exactly. The daily plan is archived as `docs/daily_plans/plan_20261212.md`.

```bash
pip install -e ".[dev,train]"
python scripts/make_synthetic_sample.py --n-markets 40 --out data/   # or build_sample.py if HF reachable
OMP_NUM_THREADS=1 python scripts/train.py --data-dir data --total-timesteps 30000 --n-envs 4 \
  --n-steps 512 --batch-size 256 --eval-freq 8000 --seed 0 \
  --extra-features logit_vw_momentum amihud_illiq_z --out-dir runs/feat_s0
python -m pytest
```
