# Evaluation — `experiment/feature-eng-20261213`

**Verdict: do not merge the features into the default training config.** Merge the test-harness fix separately.

## 1. Context & overview

Two new `FeatureTransform`s, registered through the existing `@register` decorator, so `spaces.py` routing is unchanged:

| name | file | formula |
|---|---|---|
| `chaikin_money_flow` (w=20) | `polymarket_gym/features/order_flow.py` | `CLV = ((C−L)−(H−C))/(H−L)` (0 if H=L); `CMF = Σ_w(CLV·V_usd) / Σ_w V_usd` (0 if no volume). Bounded to [−1, 1]. |
| `logit_momentum_z` (k=8, m=24) | `polymarket_gym/features/logit_momentum.py` | `ℓ = logit(clip(p,1e-4))`, `M = Σ_k Δℓ`, `σ = √expanding_mean(Δℓ²)` (min_periods=24, ffill), `Z = clip(M/(σ√k), ±5)`. |

* **No global statistics.** Only `.rolling` and `.expanding` are used.
* **NaN policy.** Each case is commented in the code. Zero range or zero volume gives a neutral 0. The warm-up scale is forward-filled, and anything still undefined becomes `z=0`.
* **Asserts in each `apply`.** Three per class: no NaN, output shape, bound.

**Leakage proofs** (`tests/test_features_leakage.py`):
* Prefix invariance at t ∈ {5, 30, 120, 199}: the value computed on `history[:t+1]` equals the value on the full history.
* Future-shift corruption: every bar after t gets `close := 1 − close.shift(-1)` and volume ×1000. Features at or before t stay bit-identical.
* Bounds, no-NaN, flat-market neutrality, and `gymnasium.check_env` with both features enabled.

**Side fix.** `tests/test_features.py::_fresh_registry` was broken on `main` (5 of 6 feature tests failing). It deleted `features.registry` from `sys.modules`, so the re-imported features registered into an orphaned dict. The suite now passes: **54 passed, 0 failed**. The features package also had pre-existing ruff violations, which are fixed, so ruff is clean on all touched files.

## 2. Metrics

**Data caveat: everything below is on synthetic data.** `huggingface.co` and `download.pytorch.org` are blocked by this environment's network policy, so `scripts/build_sample.py` cannot run. I added `scripts/build_synthetic.py`. It generates 40 markets as a logit random walk with a weak drift toward the outcome, plus larger USD trades on moves toward the outcome. Because the data was built to contain the signal these features look for, positive results here would be partly circular. These numbers test plumbing, not alpha.

**Training setup:**
* `scripts/train.py` running real SB3 PPO on torch CPU.
* 60k timesteps (65,536 actual), 4 envs, seed 0.
* Chronological split by `end_date`: 32 train markets, 8 eval markets.
* 0 of 3 debugging attempts used; no tracebacks.
* Baseline: 7 base window features. Treatment: 7 base features plus the 2 new ones.

**Out-of-sample, deterministic policy, each of the 8 eval markets played once:**

| | baseline | treatment |
|---|---|---|
| Mean episode return (fraction of cash) | **+7.9 %** | −4.9 % |
| Mean per-episode Sharpe (step rewards, not annualised) | **0.20** | −0.07 |
| Std of per-market return | 0.86 | **0.43** |
| Worst market | −100 % (two markets) | −72.8 % |
| Mean fills per episode | 8.6 | 13.5 |

**SB3 EvalCallback mean reward (3 episodes) at 10k, 20k, …, 60k steps:**
* Baseline: 632, 867, 36, 389, 271, −420
* Treatment: 0, 0, −144, 0, 242, 0

A reward of 0 means the policy stayed flat for the whole episode. The treatment policy repeatedly collapses to no-trade.

**Rank IC against next-bar Δlogit** (Spearman, pooled across markets):

| | CMF | logit_mom_z | log_return_momentum (existing) | rsi (existing) |
|---|---|---|---|---|
| train (n=5370, SE≈0.014) | 0.049 | 0.045 | 0.024 | 0.032 |
| eval (n=1536, SE≈0.026) | 0.025 | 0.016 | −0.046 | −0.001 |

**Collinearity:** ρ(lmz, log_return_momentum) = 0.64–0.67 and ρ(CMF, lmz) = 0.41–0.45.

**Cost:** the two features add about 4.2 ms per env step on 212-bar history, because they recompute over the full history every step. That is O(T) per step and O(T²) per episode. Wall-clock training was about 1.5× slower.

## 3. Adversarial pleading (RCoT): why this branch should be rejected

Working backwards from the losing outcome to the market conditions that produce it:

1. **The OOS result is a loss, and the sample cannot distinguish anything.** With 8 eval episodes and a per-market σ around 0.4–0.9, the standard error of the mean return is about 0.15–0.30. Both +7.9 % and −4.9 % are indistinguishable from zero and from each other. The honest conclusion is "no evidence of edge", and the point estimate goes the wrong way. Merging on this telemetry would be motivated reasoning.
2. **The IC is half-circular and decays out of sample.** The synthetic generator puts larger USD on informed moves, which is exactly what CMF measures. Even so, eval IC drops to about 1σ. On real Polymarket data the bars carry no trade direction. CLV is a crude proxy, and on a thin market a single whale print sets both H/L and C. CLV then measures "which trade was last", not informed pressure.
3. **A loss scenario for CMF.** Consider a market maker or arbitrage bot that walks the book upward at the end of each hour to rebalance, while informed sellers are absorbed passively. CLV comes out ≈ +1 with heavy USD volume, so CMF reads strong buying. The policy goes long on resolution day, the market resolves NO, and the position goes to −100 %. Hourly CLV cannot separate aggressive volume from passive volume. Settlement makes this a binary, fat-tailed loss, not a small one.
4. **A loss scenario for logit_momentum_z.**
   * **Non-stationarity.** The expanding-RMS scale is dominated by the early, low-information regime of a market's life. Near resolution, log-odds volatility explodes (p → 0 or 1, where logit is unbounded apart from the 1e-4 clip). Z then saturates at ±5 exactly when the move is already priced in. The feature screams "momentum" at the top of the move. That is a late-trend-chasing signal into a jump, the textbook momentum crash.
   * **Warm-up.** For the first 24 bars Z ≡ 0. In short markets, a large fraction of the episode feeds the policy a constant.
5. **Collinearity and dimensionality.** lmz duplicates 40 % of `log_return_momentum`'s rank variance. The conv extractor must learn to disentangle two near-copies from only 32 train markets. Going from 7 to 9 channels adds parameters with no new information axis. The treatment's collapse to a no-trade policy (EvalCallback = 0 in 4 of 6 checkpoints) fits a noisier gradient signal.
6. **Turnover.** Treatment trades about 57 % more (13.5 vs 8.6 fills). At 10 bps per fill on real Polymarket spreads, which are usually much wider than 10 bps, this is a direct cost. The simulated venue understates it.
7. **Engineering risk.** Recomputing over full history each step is O(T²) per episode. On real markets with thousands of hourly bars this will dominate rollout time. The `assert` guards also vanish under `python -O`.
8. **Single seed.** One seed, 60k steps. PPO variance across seeds at this budget routinely exceeds the observed gap.

**Recommendation:**
* **Merge:** the `_fresh_registry` fix, the ruff cleanup, the leakage-test template and `build_synthetic.py`.
* **Do not** add `chaikin_money_flow` or `logit_momentum_z` to any default `--extra-features` list until they beat baseline on real data across at least 5 seeds.

## 4. Next steps

1. **Get real data.** Allow `huggingface.co` in the environment's network policy, or pre-stage `data/*.parquet`, so `build_sample.py` can run. Every conclusion above is blocked on this.
2. **Multi-seed protocol.** Use at least 5 seeds per arm and report mean ± SE of OOS return and Sharpe. Evaluate on all eval markets rather than 3 random EvalCallback episodes.
3. **Prune collinearity.** Test `logit_momentum_z` as a *replacement* for `log_return_momentum` (ρ≈0.65), not an addition.
4. **Fix the near-resolution regime.** Replace the expanding RMS with a rolling or EWM scale (e.g. `ewm(halflife=48)`) so σ tracks the volatility explosion near resolution. Alternatively, gate Z by `time_to_resolution_frac`.
5. **Make features incremental.** Make them O(1) per step by caching rolling state per episode, or by precomputing on the full bar frame at reset. The prefix-invariance test already guarantees that precomputing is causal.
6. **CMF windows.** Test a shorter window (w=8). The hypothesised informed-flow edge decays within hours, and w=20 may average it away.
