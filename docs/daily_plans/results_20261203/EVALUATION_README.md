# EVALUATION — `logit_flow_z_20261203` (2026-12-03)

> **Registry name:** this feature is registered as `logit_flow_z_20261203`. It was renamed during the merge into `main` because a later run (`logit_flow_20261211.py`) already uses the name `logit_flow_z`. The runs below were made under the original name and are otherwise unchanged.

**Branch:** `experiment/feature-eng-logit-flow-z-20261203`
**Verdict of the reviewer: DO NOT MERGE into the default observation set.** The code is sound and leak-free; the evidence of alpha is not.

---

## 1. Context and overview

Earlier work registered six price-space technicals (`log_return_momentum` w=5, `sma_close` w=10, `rsi` w=14, `macd` 12/26/9, `bollinger_bands` 20/2σ, `atr` 14). None of them use volume or the fact that a Polymarket YES price is a probability. Today's feature fills that gap.

With `p_t` as the bar close and `v_t` as the bar USD volume:

```
p̃_t = clip(p_t, 1e-4, 1 − 1e-4)
ℓ_t  = ln(p̃_t / (1 − p̃_t))                          # log-odds
Δℓ_t = ℓ_t − ℓ_{t−1}            (Δℓ_0 := 0)
D_t  = Σ_{W=12} v_i·Δℓ_i / Σ_{W=12} v_i                # volume-weighted logit drift
σ_t  = rolling_std(Δℓ, 48, min_periods=8)              # trailing logit volatility
z_t  = clip(D_t / σ_t, −5, 5)   (0 when σ or Σv is degenerate)
```

**Implementation:** `polymarket_gym/features/logit_flow_20261203.py`
- Plugs into the existing `@register` registry pattern as `register(LogitFlowZScore())`. The registry holds a default instance, and the class can still be constructed for sweeps.
- Uses only `.rolling(...)` windows, with no global `.mean()` or `.std()`. Everything is vectorized pandas, and there are no `while` loops or recursion.
- NaN handling is explicit and commented. The first increment is set to 0. A zero-volume window gives drift 0. During the σ warm-up the code forward-fills, then fills with 0, which makes z = 0.
- Four in-transform assertions: valid windows, row count preserved, all values finite, clip bound holds.
- Every function is 60 lines or shorter. `ruff check` and `flake8` show zero warnings on the new files. Flake8 needs `--extend-ignore E203`, because the ruff formatter's slice spacing conflicts with that rule.
- Gym integration: setting `EnvConfig(extra_features=("logit_flow_z_20261203",))` widens `observation_space["window"]` to `(lookback, 8)`. `check_env` passes for `reset()` and `step()`.

**Leakage proofs** (`tests/test_logit_flow_20261203.py`, 6 tests, all passing):
1. Prefix invariance: corrupting every bar after t leaves `z[≤t]` bit-identical. Truncating the history gives the same z_t.
2. Shift-forward target test on an i.i.d. logit walk (N=5000): `|corr(z_t, Δℓ_{t+1})| < 0.05`. A leaky control built from `close.shift(-1)` reaches `|corr| > 0.15`, so the test is able to detect leakage.
3. Regime-append test: adding a high-volatility regime after the sample does not rescale earlier z values, which shows there are no global statistics.

**Collateral fix:** `tests/test_features.py::_fresh_registry` was broken on `HEAD`, with 4 of its 6 tests failing before today. It reset `_discovered` on the package instead of on the `registry` module, so rediscovery did nothing. The fix is small, and the full suite now passes: **51 passed**.

---

## 2. Metrics

### Data caveat (read this first)
The egress proxy blocked `huggingface.co` (HTTP 403), so the real SII-WANGZJ Polymarket sample could not be built. Every number below comes from **synthetic data** made by `scripts/make_synthetic_sample_20261203.py`:
- 40 markets, 5 days of minute trades each.
- Prices follow a logit random walk with a slow drift toward the resolved outcome.
- Trade size is independent of price, so volume carries **no** planted signal.

These results say nothing about live Polymarket alpha.

### Setup
- Pipeline: `scripts/train.py`, running SB3 PPO with `MultiInputPolicy` on a PyTorch CNN extractor.
- 100k timesteps, 2 envs, `n_steps=1024`, seeds {0, 1, 2}.
- Split is strictly chronological via `chronological_split`. The 32 earliest-resolving markets are used for training and the 8 latest for evaluation, with no shuffling.
- OOS scoring: `scripts/ab_eval_20261203.py` runs one deterministic episode per held-out market. Return is final PnL / initial cash. Episode Sharpe is mean/std of per-step reward × √n, not annualized.

### Out-of-sample results (8 held-out markets × 3 seeds)

| Arm | Mean return | Median return | Mean episode Sharpe | Hit rate |
|---|---|---|---|---|
| Baseline (7 window features) | **+4.16 %** | −5.78 % | **−0.009** | **54.2 %** |
| + `logit_flow_z_20261203` | −11.48 % | −2.32 % | −0.221 | 29.2 % |

Per seed (mean return / Sharpe):

| Seed | Baseline | + `logit_flow_z_20261203` |
|---|---|---|
| 0 | −8.9 % / −0.44 | 0.0 % / 0.00 (policy collapsed to "never trade") |
| 1 | +23.3 % / +0.36 | −15.5 % / −0.30 |
| 2 | −1.9 % / +0.06 | −19.0 % / −0.36 |

Raw per-run data: `docs/daily_plans/results_20261203_oos.json`.

### Feature diagnostics, computed outside the RL loop (hourly bars, rank correlation)

| Split | n | IC vs Δℓ_{t+1} | IC vs Σ Δℓ_{t+1..t+6} | corr(z, 5-bar log-ret momentum) | std(z) | Share of bars at the ±5 clip |
|---|---|---|---|---|---|---|
| train | 3648 | 0.064 | 0.117 | 0.568 | 0.323 | 0.0 % |
| eval | 912 | 0.085 | 0.197 | 0.579 | 0.345 | 0.0 % |

**Reading the results:** the feature *does* predict future logit drift in isolation (positive IC on both train and eval). The PPO agent with the feature still did worse on every aggregate metric. Across 3 seeds × 8 markets, the spread between seeds (−19 % to +23 %) is larger than the gap between arms, so the result is **statistically inconclusive and leans negative**.

---

## 3. Adversarial pleading: the case against merging

*Reviewer stance: a senior quant reviewing a junior's PR and looking for reasons to reject it.*

### 3.1 Reversing the chain of thought: the market in which this feature blows up
Start from the losing outcome and work backwards. Which world makes `z_t` maximally wrong?

1. **Late-resolution information shock.** In a binary market, the most important event is the resolution announcement, a jump in ℓ of ±5 or more. `z` is a 12-bar trailing average. It measures the *last* regime's drift exactly when a discontinuity has made that regime obsolete. On the bar before the jump, a slow positive drift gives a confident long. A NO resolution then settles that long at 0. **Settlement turns a small trend-following error into a total loss of the position.**
2. **Wash or spoof volume.** Polymarket has documented wash-trading incentives (airdrop farming). Volume weighting assumes size means information. A self-trading account that prints large volume at a manipulated price takes over the numerator of `D_t`. The feature then amplifies the manipulation it was meant to filter out. Under this hypothesis, volume weighting is a vulnerability, not an edge.
3. **Exhaustion and mean reversion near the boundaries.** Near p≈0.97, the logit transform turns a 1¢ move into a large Δℓ. Thin books near the bounds produce exactly those moves, and they often revert (the "favorite-longshot" effect). Because σ is trailing, it lags the regime change, so `z` reports a high-conviction trend that is really noise around a boundary.

### 3.2 Non-stationarity
- `σ_t` uses a 48-bar window, about two days at 1h bars. Polymarket markets have strongly non-stationary volatility. They are quiet for weeks, then go parabolic in the last 24h. In that final day `σ` is dominated by quiet history, so z is inflated just when signals matter most.
- The generator's drift toward resolution is constant. Real information arrival is lumpy (debates, court rulings, polls). **The positive IC measured today is very likely an artifact of the synthetic generator's built-in momentum.** Any momentum feature would score it. This is not evidence for the volume-weighted logit design.

### 3.3 Collinearity and the curse of dimensionality
- `corr(z, 5-bar momentum) ≈ 0.57`. The window already contains raw `log_return`, so the PPO CNN can compute a momentum statistic itself. The new column adds mostly *redundant* information, plus a second, slightly different scaling of the same signal. That invites the policy to overfit to their difference.
- With only 32 training markets (~2,800 episode-steps per epoch), a wider observation adds parameters to the first conv layer without adding independent information. Seed 0 collapsing to "never trade" fits a value function that was destabilized by an extra noisy input. The value loss is around 1e5 because rewards are unnormalized dollar PnL.

### 3.4 Scaling bug in spirit, if not in code
`D_t` is a weighted **mean** of 12 increments, but `σ_t` is the std of a **single** increment. The ratio is therefore about √12 smaller than a real t-statistic. Measured `std(z) ≈ 0.33`, and the ±5 clip **never binds (0.0 %)**. The clip is dead code in practice, and the feature has a much smaller dynamic range than the docstring implies. The 7 baseline window columns are not standardized either (raw `close` sits in [0, 1] while `volume_*_z` is O(1)), so the network sees features of inconsistent scale.

### 3.5 Evaluation weaknesses
- 8 evaluation markets × 3 seeds = 24 episodes. A standard error of roughly ±10 % on mean return swamps every difference reported here.
- `EvalCallback` "best" checkpoints jumped to +2,400 USD for some seeds while the final policies were negative. Training is unstable, and conclusions about *features* are second-order to that.
- Synthetic data only (see §2). **No result in this document is admissible evidence of live edge.**

**Conclusion:** keep the module, because it is correct, tested, and opt-in via `--extra-features`. **Do not** add it to any default feature set, and do not claim alpha.

---

## 4. Next steps (based strictly on today's telemetry)

1. **Fix the evaluation substrate before the next feature.** Get HuggingFace access (allow `huggingface.co` in the environment network policy) and rerun this exact A/B on real markets. Every other conclusion depends on this.
2. **Stabilize the learner first.** Wrap the envs in `VecNormalize` (reward + obs), or switch the reward to log-return of portfolio value. A value loss of about 1e5 and the seed-0 collapse show that optimisation noise currently dominates feature effects.
3. **Rescale `logit_flow_z_20261203` as a real t-statistic:** `D_t · √W_eff / σ_t`, where `W_eff = (Σv)² / Σv²` is the effective sample size of the volume weights. Then check whether the ±5 clip ever binds.
4. **Ablate collinearity.** Run `logit_flow_z_20261203` *instead of* raw `log_return`, not alongside it. Also run a volume-free logit drift as a control, to isolate whether volume weighting adds anything beyond logit momentum.
5. **Run a statistically meaningful A/B:** at least 5 seeds and at least 30 evaluation markets. Report bootstrap CIs on the difference in mean episode Sharpe.
6. **Add a regime-aware σ** (an EWMA with a short half-life, or the max of short and long σ) to reduce the end-of-life volatility mismatch in §3.2.
