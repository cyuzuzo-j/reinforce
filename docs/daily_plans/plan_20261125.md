# Daily Plan — 2026-11-25 — `logit_flow_z`

## 0. Historical context (STATE 1 findings)

| Registered feature | Space | Volume-aware | Normalisation | Hyper-params |
|---|---|---|---|---|
| `sma_close` | probability (raw level) | no | none | window=10 |
| `log_return_momentum` | log-probability | no | none (raw scale) | lookback=5 |
| `rsi` | probability diffs | no | bounded [0,1] | window=14 |
| `macd` | probability / close | no | divide by close | 12/26/9 |
| `bollinger_bands` | probability / close | no | divide by close | 20, 2σ |
| `atr` | probability / close | no | divide by close | 14 |

No `experiment/*` branches exist, so this is the first feature-engineering iteration.
None of the existing features (a) live in **log-odds space**, (b) condition on
**traded volume**, or (c) are **adaptively normalised** with strictly-past
statistics. Today's feature covers all three. Its techniques and hyper-parameters
do not duplicate anything already in the repo.

## 1. Mathematical definition

Let `p_t` be the bar close, ε = 1e-4, `L` = 12 (flow window), `m` = 24 (z-score warm-up).

1. Log-odds: `ℓ_t = log(p̃_t / (1 − p̃_t))`, with `p̃_t = clip(p_t, ε, 1 − ε)`
2. Logit drift: `Δℓ_t = ℓ_t − ℓ_{t−1}`, with `Δℓ_0 := 0`
3. Flow weight: `w_t = log(1 + volume_usd_t)`
4. Volume-weighted logit momentum:
   `M_t = Σ_{i=0}^{L−1} w_{t−i} Δℓ_{t−i} / max(Σ_{i=0}^{L−1} w_{t−i}, 1e-9)`
5. Causal z-score using strictly-past expanding moments:
   `μ_t = mean(M_0 … M_{t−1})`, `σ_t = std(M_0 … M_{t−1})` (expanding, `min_periods = m`, then `.shift(1)`)
   `z_t = clip((M_t − μ_t) / max(σ_t, 1e-6), −5, 5)`
6. Imputation: rows before warm-up are NaN, so we forward-fill and then fill with 0.
   0 is the neutral prior meaning "no evidence of abnormal flow".

Output column: `logit_flow_z` (float32), appended to the observation window.

## 2. Theoretical edge (alpha)

* **Log-odds geometry.** Binary-market prices are compressed near 0 and 1. A
  move from 0.95 to 0.96 carries more information (Δℓ ≈ 0.23) than a move from
  0.50 to 0.51 (Δℓ ≈ 0.04). In probability space the agent sees those as equal.
* **Informed-flow persistence.** Microstructure theory (Kyle 1985; Easley et al.,
  PIN/VPIN) holds that price moves carried by heavy volume are more likely to be
  informed and to persist. Thin-volume moves are more likely noise that mean-reverts.
  Weighting Δℓ by `log1p(volume)` gives more weight to the first kind.
* **Regime adaptivity.** Each market has its own volatility scale. A per-episode
  expanding z-score makes the signal comparable across markets without using the
  global (look-ahead) moments that the governance rules forbid.

## 3. Validation strategy

1. **Prefix-invariance proof.** For every t, feature(history[:t+1])[t] must equal
   feature(history)[t]. Any dependence on future bars breaks this equality.
2. **Future-perturbation test.** Replace every bar after t with random noise.
   Values at ≤ t must stay bit-identical.
3. **Forward-shifted target test.** On an i.i.d. logit random walk, take the target
   `r_{t+1}` (`.shift(-1)`). We require |corr(z_t, r_{t+1})| < 4/√n, i.e. no
   leakage. We also require corr(z_t, r_t) > 0.2, which shows the test can detect
   a real relationship.
4. **Invariants.** There are ≥2 `assert`s inside the class (no NaN/inf, row count
   preserved, bounded in [−5, 5]). The class also has to pass the env's
   `gymnasium.utils.env_checker.check_env` with the enlarged observation space.
5. **Chronological training split.** `chronological_split` sorts markets by
   `end_date`, and the latest 20% become eval. No shuffling across time.
   Baseline and `logit_flow_z` PPO runs use the same seed, the same timesteps and
   the same split. A deterministic backtest on the eval markets reports Sharpe and return.
