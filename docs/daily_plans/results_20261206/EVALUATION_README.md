# EVALUATION — `experiment/feature-eng-2026-12-06-logit-flow`

**Verdict of the reviewer: DO NOT MERGE the features into the default training config.**
Merge the leakage-test infrastructure and the `_fresh_registry` fix on their own if you want them.

---

## 1. Context & Overview

Every feature in the registry so far works in raw price space, ignores volume, and none
of them is normalised by a causal statistic. This branch adds two registered transforms
in `polymarket_gym/features/logit_momentum_amihud.py` (originally `logit_flow.py`; renamed when merging main, which already uses that filename):

| feature | formula (all on `history_df`, causal) |
|---|---|
| `logit_momentum_z` | `r_t = Δ logit(clip(p_t, 1e-4, 1-1e-4))`; `clip( Σ_{12} r / (sqrt(expanding_mean_{min 24}(r²))·√12 + 1e-8), ±5 )` |
| `amihud_illiquidity_z` | `A_t = |r_t|/(vol_usd_t+1)`; `x = log1p(1e3·rolling_mean_{24}(A))`; `clip( (x − expanding_mean(x)) / (expanding_std(x)+1e-8), ±5 )` |

The idea: a logit increment approximates a Bayesian evidence update, so dividing it by
realised logit volatility gives an "evidence drift" t-statistic that can be compared across
markets. Amihud price impact per dollar tells informed consensus apart from cheap noise moves.

**NaN policy:** `inf → NaN → ffill → 0.0`. Warm-up bars get the neutral value. Nothing is
back-filled. **Asserts in each class:** required columns exist, output shape equals window length,
every value is finite, every value is within the clip bounds.

### Leakage proof (tests/test_logit_momentum_amihud.py, all passing)
1. **Prefix invariance:** the value at `t` computed from `history[:t+1]` matches the value from
   the full history to within 1e-12 (checked at 8 cut-points, including the warm-up boundary).
2. **Future perturbation:** randomising every bar after `t` leaves the values at or before `t` bit-identical.
3. **Shifted target:** on a 5,000-bar martingale, |corr(feature_t, r_{t+1})| stays below 4/√N.
   A deliberately leaky control (`shift(-1)`) is detected at above 3× that bound, so the test has power.
4. `check_env` passes with the enriched `(lookback, 9)` observation; `reset()` and `step()` stay finite.

Full suite: **57 passed**. Before this branch, 5 tests in `test_features.py` were already failing,
because `_fresh_registry` deleted the `registry` module and reset the flag on the wrong module.
That is fixed here.

## 2. Metrics

### Environment caveat (read this first)
The real SII-WANGZJ dataset **could not be downloaded**: the sandbox network policy returns 403
for huggingface.co. Every number below comes from a **synthetic** dataset in the loader's schema:
- 60 markets, ~125k trades
- logit random walk with σ=0.03 per trade
- latent drift toward the true outcome with heterogeneous strength U(0,3), shaped as t²
- volume that rises toward resolution

The split is chronological by `end_date` (48 train / 12 eval), with no shuffling.
This is a smoke test of the pipeline, **not evidence of alpha on Polymarket**.

### Training (`scripts/train.py`, SB3 PPO with the PyTorch `PolicyFeatures` extractor, 100k steps, 4 envs, seed 0)

| | baseline (7 feats) | + logit_momentum_z + amihud_illiquidity_z (9 feats) |
|---|---|---|
| final train `ep_rew_mean` | 11.6 | 58.2 |
| train `ep_rew_mean` trajectory | 15→−123→415→…→11.6 | 110→−205→…→204→58.2 |
| explained_variance (final) | 0.129 | 0.066 |
| EvalCallback reward (all 5 checkpoints) | **0.00 ± 0.00** | **0.00 ± 0.00** |
| throughput | ~97 fps | ~60 fps (−38%) |

### Held-out evaluation (all 12 chronologically-last markets, 2,076 bars)

| policy | arm | mean ep. return | median | win rate | episode Sharpe | per-bar Sharpe (ann.) | fills |
|---|---|---|---|---|---|---|---|
| deterministic | baseline | 0.00% | 0.00% | 0% | 0.00 | 0.00 | **0** |
| deterministic | logit | 0.00% | 0.00% | 0% | 0.00 | 0.00 | **0** |
| stochastic | baseline | **+44.8%** | +8.8% | 58% | **+0.24** | −2.07 | 557 |
| stochastic | logit | −12.1% | −4.3% | 50% | −0.21 | −2.16 | 563 |

### Offline information coefficient (Spearman, pooled bars)

| feature | IC next-bar (train) | IC next-12 (train) | IC next-bar (eval) | IC next-12 (eval) |
|---|---|---|---|---|
| logit_momentum_z | 0.034 | 0.087 | −0.002 | −0.026 |
| amihud_illiquidity_z | −0.006 | 0.019 | 0.006 | 0.024 |
| rsi (existing) | 0.029 | 0.093 | −0.012 | −0.029 |
| macd (existing) | 0.035 | 0.106 | −0.011 | −0.034 |

Collinearity in train: ρ(`logit_momentum_z`, `rsi`) = **0.863**, ρ(·, `macd`) = 0.667,
ρ(·, `log_return_momentum`) = 0.591. `amihud_illiquidity_z` is roughly orthogonal to everything (|ρ| < 0.04).

## 3. Adversarial Pleading (against merging)

*The reviewer's position, reasoning backward from catastrophic loss to its cause (RCoT).*

**Start from the loss.** Picture an agent trained with `logit_momentum_z` that loses most of
its capital on a basket of markets. What world causes that?
- The agent learned "high z ⇒ buy".
- A market sits at p = 0.97. A thin 2-trade bar prints 0.985 and then 0.99.
- In logit space that is +0.4 and +0.5. Because the expanding σ was estimated on calm early bars
  where logit moves were tiny, the z-score saturates at +5.
- The agent buys at 0.99 plus fees. The market then resolves NO on a surprise (a court ruling,
  a disputed oracle). It loses 99¢ on the token to gain at most 1¢.

The logit transform **amplifies exactly the tail region where the payoff is most asymmetric
against the buyer**. That is a structural flaw, not bad luck. The ±5 clip hides the problem:
every near-certain market looks maximally "convicted".

**Non-stationarity.**
- The expanding σ has an infinite memory. Polymarket volatility rises sharply into resolution,
  and my own synthetic data reproduces that.
- So late-life bars are measured against a stale, low σ, and the feature systematically inflates
  |z| near expiry. That is precisely where `time_to_resolution_frac` already carries the signal.
- The feature partly re-encodes time-to-expiry with a lag. It is a confound, not new information.
- The same problem hits the expanding mean and std of `amihud_illiquidity_z`, whose volume regime
  shifts by orders of magnitude over a market's life.

**Collinearity.**
- ρ = 0.86 with RSI(14) means the feature is mostly RSI in a different unit.
- The MLP extractor sees 32 × 9 inputs from fewer than 50 training markets. That is two more
  correlated columns and 64 more input dimensions, with no extra samples.
- Explained variance halved (0.129 → 0.066). That fits a critic that is having a harder time,
  not an easier one.

**The evidence does not support the alpha claim.**
- The deterministic policy never trades in *either* arm. The headline A/B therefore compares
  two "do nothing" policies, and **the features cannot have helped or hurt the evaluated agent**.
- In the stochastic rollouts the enriched arm is *worse*: −12.1% vs +44.8% mean episode return,
  episode Sharpe −0.21 vs +0.24.
- With n = 12 episodes and one seed, the difference is not significant in either direction.
- The higher training `ep_rew_mean` (58 vs 12) is a single noisy endpoint of a trajectory that
  swings by ±400. Citing it would be p-hacking.
- Out-of-sample IC is around 0 or negative for *all* momentum features, the new one included.
  The train IC does not survive the chronological split.

**Engineering cost.**
- Training throughput drops 38%, because `pandas.rolling/expanding` is recomputed over the
  whole history on every `step()`, which is O(T) per step and O(T²) per episode.
- On real markets with thousands of bars this becomes the bottleneck.

**Data provenance.**
- Every number is on synthetic data whose generator I wrote today. The drift is t², toward the
  outcome, which is a built-in momentum edge.
- If the features fail to help *even here*, there is no reason to expect them to help on real
  data. If they *had* helped, that would only prove they detect a process I designed.

**Conclusion:** reject the features as a default. The leakage tests and the registry-reset fix
are worth keeping.

## 4. Next Steps (driven by today's telemetry)

1. **Fix policy collapse before any more feature work.** Both arms reach a deterministic
   argmax of "never trade". Feature A/B tests mean nothing until the agent trades out-of-sample.
   - Try reward scaling: PV deltas of ~±100 on 1,000 cash make the value targets noisy.
     Normalise by initial cash, or use `VecNormalize(norm_reward=True)`.
   - Try a small entropy-coef sweep.
   - Try `invalid_action_penalty > 0`.
2. **Get real data.** Allowlist `huggingface.co` in the environment network policy, or ship a
   cached `data/` sample, so `scripts/build_sample.py` can run.
3. **Run multiple seeds.** Use at least 5 seeds per arm and report the mean ± CI of held-out
   episode Sharpe. A single seed with 12 eval episodes cannot separate signal from noise.
4. **Rework the logit feature or drop it.** Replace the expanding σ with a rolling or EWM σ
   (halflife ≈ 48 bars) to track the vol ramp. Keep only `amihud_illiquidity_z` (orthogonal,
   |ρ| < 0.04) for the next A/B, and drop or replace RSI to avoid the 0.86 collinearity.
5. **Performance:** cache feature state incrementally per episode, or precompute per market in
   `HistoricalFeed`. The prefix-invariance tests make this safe to do.
