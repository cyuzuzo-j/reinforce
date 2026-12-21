# Evaluation — `experiment/feature-eng-2026-12-18`

**Feature:** `logit_momentum_z` (registry name), `polymarket_gym/features/logit_momentum.py`
**Verdict of this review: DO NOT MERGE the feature into the default feature set yet.**
The supporting fixes (test registry reset, synthetic data generator, OOS evaluator) are fine to cherry-pick.

---

## 1. Context & Overview

Polymarket YES prices are probabilities. Existing features (`sma_close`,
`log_return_momentum`, `rsi`, `macd`, `bollinger_bands`, `atr`) all live in
price space. Today's feature moves momentum into log-odds space and
normalises it by a causal volatility estimate:

```
p̃_t   = clip(p_t, 0.01, 0.99)
ℓ_t   = ln(p̃_t / (1 − p̃_t))
Δℓ_t  = ℓ_t − ℓ_{t−1}                         (Δℓ_0 = 0)
M_t   = Σ_{i=0}^{7} Δℓ_{t−i}                   (k = 8, rolling sum)
σ_t   = rolling_std(Δℓ, W=48, min_periods=8)  → ffill
z_t   = clip(M_t / (σ_t·√8 + 1e-6), −5, 5)    → NaN/inf → ffill → 0
```

No global statistics are used. Causality is proven by tests
(`tests/test_logit_momentum.py`): prefix invariance at every 7th bar, and a
"shifted-target" test that overwrites the future with the forward-shifted
(and reversed) close series for shifts 1/5/24 and asserts bit-identical past
values. In-class asserts: finite output, row count preserved, |z| ≤ 5.
Registered via `@register`; the observation `window` grows from
`(32, 7)` to `(32, 8)` through the existing `EnvConfig.extra_features`
routing (no core if/else changes). `check_env` passes.

Also fixed: `tests/test_features.py::_fresh_registry` reset
`features._discovered` on the package, but the flag lives in
`features.registry` since commit `6bab844`. 5 tests were failing on `main`;
all 53 tests now pass.

## 2. Metrics

### Environment caveat (read first)
`huggingface.co` is blocked by this session's network policy, so the real
SII-WANGZJ dataset could **not** be downloaded. All numbers below come from
`scripts/make_synthetic_sample.py` (60 synthetic markets, latent logit random
walk with weak drift toward outcome, noisy trade observations). **They are
pipeline-validation telemetry, not evidence of real-market alpha.** The DGP
contains drift by construction, which is biased *in favour of* momentum
features — and the feature still did not help.

### Training (real SB3 PPO + PyTorch pipeline, `scripts/train.py`)
Chronological split by `end_date` (48 train / 12 eval markets, no shuffling).
80k timesteps, 2 envs, n_steps 1024, batch 256, seeds 0 and 1, identical
hyper-parameters across arms. Zero runtime debugging attempts were needed
for training (1 attempt used on the pre-existing test-registry bug).

| Run | OOS mean return | OOS episode Sharpe | Trades / market | EvalCallback reward (all 8 checkpoints) | Final value loss |
|---|---|---|---|---|---|
| baseline s0 | 0.00% | 0.00 | 0.0 | 0.0 | 8.4e3 |
| baseline s1 | 0.00% | 0.00 | 0.0 | 0.0 | 1.2e4 |
| + logit_momentum_z s0 | 0.00% | 0.00 | 0.0 | 0.0 | **1.4e5** |
| + logit_momentum_z s1 | 0.00% | 0.00 | 0.0 | 0.0 | 1.1e4 |

(`scripts/oos_eval.py`, deterministic policy, all 12 held-out markets.)

**Every policy, with and without the feature, collapsed to "never trade"
under deterministic evaluation.** Stochastic rollout `ep_rew_mean` oscillates
between roughly −390 and +370 with no trend in either arm; entropy decays
only from 1.10 to ~0.8–1.05. There is no measurable Sharpe or return gain.
The feature cannot be credited or blamed by RL telemetry today: the learner
itself is the bottleneck (unscaled dollar rewards → value loss 1e4–1e5).

### Information coefficient (Spearman, forward logit change, pooled bars)

| Horizon | Split | IC `logit_momentum_z` | IC `log_return_momentum` |
|---|---|---|---|
| 1 bar | train | −0.023 | −0.031 |
| 1 bar | eval | −0.044 | −0.039 |
| 8 bars | train | **+0.050** | +0.015 |
| 8 bars | eval | **−0.048** | −0.050 |

Rank correlation between the two momentum features: **0.66 (train), 0.69 (eval)**.

## 3. Adversarial Pleading (against merge)

*Reviewer persona: senior quant reviewing a junior's PR, looking for reasons to reject.*

**Reversing chain-of-thought — the market in which this feature blows up.**
Start from the catastrophic outcome: the agent goes long on a high `z` and
loses everything at settlement. Work backward: what must be true? (a) `z` was
high because the logit moved several σ in 8 bars; (b) σ was tiny because the
market had been quiet for 48 bars; (c) the move was a single noisy print, a
thin-book sweep, or a pre-resolution "rumour" spike that later fully reverses;
(d) the market resolved the other way. Every step is ordinary on Polymarket:
long quiet stretches with almost no trades, followed by one whale order.
Quiet stretches push `σ_t` toward 0, so the denominator drops toward δ and
`z` saturates at ±5 on a *single* tick. The feature is most confident exactly
when the evidence is thinnest. That is the opposite of what a t-statistic
should do.

Specific objections:

1. **The only out-of-sample signal is the wrong sign.** At 8 bars the IC is
   +0.050 in-sample and −0.048 out-of-sample. That is a textbook sign flip, the
   fingerprint of a non-stationary or spurious relation. Even on synthetic
   data *built with* drift, the chronologically later markets reverse.
2. **The 1-bar IC is negative in both splits.** Closes are last-trade prices,
   so bid/ask bounce and print noise mean-revert. A momentum feature fed to an
   agent that rebalances every bar invites it to buy the top of the bounce and
   pay 10 bps each way.
3. **Collinearity.** A rank correlation of 0.66–0.69 with `log_return_momentum`
   means most of the new column repeats an existing one. Adding near-duplicate
   channels to a Conv1d with no regularisation is a dimensionality cost with
   no clear marginal information.
4. **Normaliser instability.** `σ_t·√k` assumes i.i.d. increments. Logit
   increments are heavy-tailed and volatility-clustered, and they explode
   near p→0/1 (clip at 0.01/0.99 caps ℓ at ±4.6, so a 0.99→0.995 tick is
   silently zeroed while 0.50→0.52 isn't). The ε clip is an arbitrary,
   un-tuned hyper-parameter that controls where the feature goes blind.
   That is exactly the near-resolution regime where the money is made.
5. **ffill of σ is a stale-state hazard.** After a warm-up gap, carrying
   the last σ forward is causal but can be very stale. It is a defensible
   imputation, not a calibrated one.
6. **Seed-0 value loss ×10 (1.4e5 vs ~1e4).** One feature arm had a much
   more unstable critic. With n=2 seeds that proves nothing, and it
   doesn't support the feature either.
7. **The RL experiment has no statistical power.** Twelve eval markets, two
   seeds, and every policy degenerate. Any claim of improvement would be
   p-hacking.
8. **Synthetic data.** The validation never touched real Polymarket
   microstructure. Merging on this evidence would be negligent.

**Recommendation:** keep the feature registered (it's opt-in via
`--extra-features` and its causality is proven), but **do not** add it to any
default or production config.

## 4. Next Steps (prescribed by today's telemetry)

1. **Fix the learner before testing more features.** Every arm collapsed to
   no-trade. Scale rewards (e.g. reward / `initial_cash`, or log-PV change)
   and/or add `VecNormalize(norm_reward=True)`, then re-run the baseline
   until deterministic eval actually trades. Feature A/B tests mean nothing
   until this works.
2. **Restore real data access.** Allow `huggingface.co` in the environment's
   network policy, or pre-stage `data/*.parquet`, so the next run uses
   SII-WANGZJ markets instead of synthetic ones.
3. **Harden the normaliser:** floor σ with an expanding-median of σ
   (`σ_t ← max(σ_t, 0.5·expanding_median(σ))`) so quiet periods cannot
   saturate z. Also gate z by trade activity (zero out when
   `rolling_sum(n_trades, k) < N`).
4. **Exploit the negative 1-bar IC instead of fighting it:** test a short-
   horizon *reversal* feature (−Δℓ_t / σ_t) on real data. It is
   orthogonal to today's 8-bar momentum.
5. **Deduplicate:** if logit momentum survives on real data, prune
   `log_return_momentum` (ρ≈0.67) rather than stacking both.
6. Increase statistical power: ≥5 seeds and ≥50 eval markets before quoting
   any Sharpe.

## Reproduce

> **Archive note (2026-12-21):** these numbers came from the *drift* synthetic
> generator in commit `f720308`, which was later replaced on `main` by a driftless one.
> To reproduce exactly, run `git show f720308:scripts/make_synthetic_sample.py > /tmp/gen.py`
> and use that generator instead of the first command below.

```bash
python scripts/make_synthetic_sample.py --out data/ --n-markets 60
python scripts/train.py --data-dir data --total-timesteps 80000 --n-envs 2 \
  --n-steps 1024 --batch-size 256 --seed 0 --out-dir runs/lmz_s0 \
  --extra-features logit_momentum_z
python scripts/oos_eval.py runs/lmz_s0 logit_momentum_z
pytest -q
```
