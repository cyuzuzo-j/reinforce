# Evaluation — `experiment/feature-eng-2026-12-16`

**Feature:** `logit_momentum_z` (`polymarket_gym/features/logit_momentum.py`)
**Verdict from the reviewer:** **do not merge into the default observation set.** Merging the class as an *opt-in* registry entry is acceptable; see the case against below.

---

## 1. Context and overview

All six existing features (`sma_close`, `log_return_momentum`, `rsi`, `macd`,
`bollinger_bands`, `atr`) work in raw or log price space. Polymarket YES prices are
probabilities in (0, 1), so momentum in price space is mechanically compressed near the
bounds, and none of the existing signals is scaled by the current volatility regime.

Today's feature is a time-series momentum t-statistic in log-odds space:

```
ℓ_t = ln(p̃_t / (1 − p̃_t)),        p̃_t = clip(p_t, 1e-4, 1 − 1e-4)
r_t = ℓ_t − ℓ_{t−1}                (r_0 := 0)
M_t = Σ_{i<6} r_{t−i}               rolling(6, min_periods=1).sum()
σ_t = std(r_{t−47..t})              rolling(48, min_periods=12).std(ddof=1)
z_t = clip(M_t / (σ_t·√6 + 1e-6), −5, 5)
```

* **Imputation:** warm-up rows with fewer than 12 bars have no σ, so z is NaN there.
  Forward-fill carries only past values, and the leading NaNs are then zero-filled, which reads as no signal.
* **Causality:** only `rolling` windows are used. There is no global `.mean()`/`.std()` and no scaler.
* **Registry:** `@register` on a dataclass. The env picks it up with
  `EnvConfig(extra_features=("logit_momentum_z",))` / `--extra-features logit_momentum_z`,
  and the observation `window` grows from `(32, 7)` to `(32, 8)`. `check_env` passes on both
  `reset()` and `step()`.
* **In-class assertions:** output length equals the window length, every value is finite, and `|z| ≤ clip`.

### Leakage proofs (`tests/test_logit_momentum.py`, all passing)

| test | what it proves |
|---|---|
| `test_prefix_invariance` | z computed on `history[:t+1]` ≡ z[t] computed on the full history |
| `test_future_shock_does_not_leak` | randomising every close after t leaves z[≤t] bit-identical |
| `test_forward_shifted_target_uncorrelated` | on a 5k-bar logit random walk: \|ρ(z, r_{t+1})\| < 0.1 and ρ(z, past momentum) > 0.9 |
| `test_price_level_invariance` | the same log-odds path shifted +2.5 nats (toward the bound) gives the same z |
| `test_env_observation_includes_feature` | Gymnasium `check_env`, obs shape `(8, 7+1)`, finite after `step` |

Side fix: `tests/test_features.py::_fresh_registry` reset `_discovered` on the package
instead of on the `registry` module, so re-discovery never ran and **5 existing tests
were failing on `main`**. They are fixed, and the full suite now passes (53 tests). Ruff is clean on the touched files.

---

## 2. Metrics

### Caveat: the data is synthetic

`huggingface.co` is blocked by this sandbox's network policy (HTTP 403 from the proxy), so
`scripts/build_sample.py` could not fetch the real Polymarket dataset. Training ran on a
**seeded synthetic dataset with the real schema**: 80 markets × 10 days of 5-minute trades.
Log-odds follow a Brownian bridge toward the resolved outcome (±4), with two-state persistent
volatility. The generator script was not committed. **None of the numbers below say anything
about real-market alpha.** They only show that the pipeline works and that the policy behaves
differently with the feature.

### Setup

`scripts/train.py` running the real SB3 PPO on PyTorch, with the `MultiInputPolicy` and the Conv1d `PolicyFeatures` extractor.
60k timesteps, 4 envs, 2 seeds per arm. `chronological_split` sorts markets by `end_date`, puts the
latest 20 % in eval (16 markets) and does no shuffling. Out-of-sample evaluation is a deterministic rollout over
every held-out market.

| run | mean ep. return | median ep. return | hit-rate | per-step Sharpe | ann. Sharpe (hourly) | mean exposure |
|---|---|---|---|---|---|---|
| baseline s0 | **+102.2 %** | +39.5 % | 62.5 % | 0.0178 | 1.67 | 99.5 % |
| baseline s1 | +102.2 % | +39.5 % | 62.5 % | 0.0178 | 1.67 | 99.5 % |
| `logit_momentum_z` s0 | +39.9 % | **+43.9 %** | 62.5 % | **0.0305** | **2.86** | 41.3 % |
| `logit_momentum_z` s1 | +100.7 % | +38.4 % | 62.5 % | 0.0189 | 1.77 | 94.5 % |

EvalCallback mean reward over 3 episodes at 20k / 40k / 60k steps, seed 0:
baseline 457 / 2949 / 890, feature 206 / 1916 / 842.

### Feature diagnostics (train markets, n = 12,224 bars, Spearman)

| | z | log_return_momentum | rsi | fwd 1-bar logit return |
|---|---|---|---|---|
| **z** | 1 | **0.795** | 0.617 | **0.003** |

### Compute cost

Feature runs reached about 260 fps, against about 700 fps for the baseline on the same 4 CPU cores.

---

## 3. Adversarial pleading: the case against merging

*Reviewer's stance: this is a junior's PR, and I am looking for reasons to reject it.*

**3.1 There is no evidence of edge, only a change in behaviour.** Both baseline seeds collapsed to
the same degenerate policy: buy YES and hold (99.5 % exposure). Its "Sharpe" is just the
YES base rate of 16 eval markets. With the feature, one seed traded (41 % exposure) and gave up
**62 percentage points of mean return** for a higher per-step Sharpe. The other seed collapsed to
buy-and-hold as well. Two seeds and 16 markets give a confidence interval wide enough to hold
any sign. The same-sign hit-rate in all four runs (10/16) shows the eval set is dominated by
settlement outcomes, not by trading. The 1-bar forward IC is **0.003**: the feature has no
linear predictive content for the next bar, even on data whose generator *has* a drift.

**3.2 Reversed chain of thought: the market in which this feature is catastrophic.**
Work backwards from the worst loss. The policy learns "high z means stay long". The worst case is a
market where a large, low-noise move in log-odds is *followed by a reversal*. On Polymarket that
is the normal pattern for:
1. **Whale or wash prints in thin books.** One large order moves p from 0.30 to 0.45 in an hour
   that had been quiet. σ_t was small, so z hits +5, the most bullish reading possible. The book then
   refills and p reverts. *Dividing by trailing σ amplifies the signal exactly when the
   move is least likely to be information*: in thin markets a low σ means no trading, not
   calm consensus.
2. **Resolution-window cliffs.** Close to `end_date`, log-odds diverge to ±9 (the clip at 1e-4).
   A path that goes 0.97 → 0.995 → 0 is a +1.8 nat move followed by an approximately −14 nat
   one. The 48-bar σ is still calibrated to the earlier regime, so the feature saturates at ±5 and
   says nothing about the size of the tail. The agent holds into a binary settlement, where the loss is
   the whole position.
3. **Stale bars.** `build_bars` forward-fills `close` on empty bars, giving r = 0. Long quiet
   stretches push σ toward 0 and δ = 1e-6 becomes the denominator, so the *first* real print
   after a gap produces |z| = 5 whatever its economic size. The feature is a
   **"time since last trade" detector** in disguise.

**3.3 Non-stationarity.** σ uses a fixed 48-hour window, but prediction-market volatility is
structurally non-stationary. It rises toward resolution (the Brownian-bridge variance profile) and
jumps on news. So the meaning of z = 2 changes over a market's lifetime, and that drift is
correlated with `time_to_resolution_frac`, which the agent already sees. The synthetic data uses a
stationary volatility process, so it hides this completely. **Real-data behaviour is untested.**

**3.4 Collinearity and dimensionality.** ρ = 0.795 with `log_return_momentum` and 0.617 with
`rsi`. If someone enables all three, the Conv1d gets about 1.5 effective momentum channels spread over 3 inputs,
which adds variance to the first-layer weights for no gain in information. With only 64
eligible training markets, each extra channel is a meaningful overfitting risk. The
policy already has `log_return` in the base window, and the CNN can learn a 6-tap sum
from it directly. Most of z is a deterministic linear filter of an input the model already has.

**3.5 Engineering cost.** The registry design recomputes every feature over the **full
history** on every `step()`, so cost per episode is O(T²). Training throughput fell about 2.7×.
That cost belongs to the existing architecture, but this PR makes it worse and does nothing to address it.

**3.6 Methodology debt.** The evaluation uses a single chronological split with no walk-forward
folds, no purge or embargo between train and eval (markets overlap in calendar time), and
`ann_sharpe_hourly` treats every hour of every market as i.i.d., which overstates
significance. Rewards are raw dollars, which explains the 1e5-scale value loss in the logs. Under
those conditions PPO cannot tell features apart, and that alone may explain the null result.

**Bottom line:** keep the class, because it is correct, causal, tested and opt-in. **Do not** add it to any
default feature set and do not cite the Sharpe numbers above.

---

## 4. Next steps (from today's results)

1. **Get real data into the loop.** Allow `huggingface.co` in the environment's network
   policy, or cache `data/*.parquet` in the environment setup, so the next run gives real evidence.
2. **Fix the evaluation before adding features.** Collapse to buy-and-hold makes every A/B a
   null. Normalise rewards (log-PV return, or `VecNormalize(norm_reward=True)`), use 5+ seeds,
   and use walk-forward folds with a calendar embargo.
3. **Harden the denominator:** σ_t ← max(σ_t, σ_floor), with σ_floor a trailing
   `expanding(min_periods=48).quantile(0.1)` of σ. Also count bars with `n_trades > 0` instead of
   wall-clock bars, so stale gaps cannot create |z| = 5 spikes.
4. **Prune for collinearity:** test `logit_momentum_z` *instead of* `log_return_momentum`,
   not alongside it.
5. **Throughput:** cache per-episode feature series in the feed (compute once on `reset()`,
   slice causally on `step()`), with a test that the cached and recomputed values match. This would recover about 2.7× training speed
   for every future feature experiment.
