# Daily Plan — 2026-12-03 — `logit_flow_z` (Volume-Weighted Logit Drift Z-Score)

## 0. Historical context
Registered features on `main` / `feat/polymarket-gym`: `log_return_momentum` (w=5),
`sma_close` (w=10), `rsi` (w=14), `macd` (12/26/9), `bollinger_bands` (20, 2σ), `atr` (14).
All operate on raw price space and ignore volume. No `experiment/feature-eng-*` branch
exists yet. Today's feature is deliberately orthogonal: **probability (logit) space +
volume weighting + causal volatility normalisation**.

## 1. Mathematical formula
Let `p_t` be the bar close (a YES-token price, i.e. an implied probability) and `v_t` the bar USD volume.

1. Clip: `p̃_t = clip(p_t, ε, 1-ε)`, ε = 1e-4.
2. Log-odds: `ℓ_t = ln(p̃_t / (1 - p̃_t))`.
3. Logit increment: `Δℓ_t = ℓ_t − ℓ_{t−1}` (Δℓ_0 := 0).
4. Volume-weighted logit drift over a trailing window W (default 12 bars):
   `D_t = Σ_{i=t−W+1..t} v_i Δℓ_i / max(Σ_{i=t−W+1..t} v_i, δ)`
5. Causal volatility scale over trailing window V (default 48 bars, min_periods 8):
   `σ_t = rolling_std(Δℓ, V)_t`
6. Feature: `z_t = clip(D_t / (σ_t + δ), −5, 5)`, δ = 1e-8.

Every statistic is a `.rolling(...)` window ending at t — no global `.mean()`/`.std()`.

## 2. Theoretical edge (alpha)
* Price-space returns in a bounded [0,1] market are heteroskedastic by construction:
  a 1¢ move at p=0.50 is noise, at p=0.02 it is a 50% repricing. The logit transform
  makes increments comparable across the probability range (the natural parameter of a
  Bernoulli belief), so the agent's window is not dominated by mid-range contracts.
* Weighting by USD volume separates *informed repricing* (news absorbed with size) from
  thin-book drift / quote flicker. The hypothesis is that volume-confirmed belief drift
  persists (slow information diffusion among prediction-market participants), while
  unconfirmed drift mean-reverts.
* Dividing by the trailing σ of Δℓ yields a signal-to-noise ratio that is stationary
  across markets with very different liquidity regimes.

## 3. Validation strategy
1. **Prefix-invariance test**: z computed on history[:t] equals z on full history at t
   for random t; corrupting all bars > t leaves z[≤t] unchanged.
2. **Shift-forward leakage test**: on an i.i.d. logit random walk (N=5000), the
   correlation between z_t and the forward target Δℓ_{t+1} (`shift(-1)`) is ≈0
   (|ρ| < 0.1), while a deliberately leaky control that includes Δℓ_{t+1} has |ρ| > 0.3.
   Proves the test can detect leakage and that the feature does not leak.
3. **Integrity asserts** inside the transform: no NaN/inf, row count preserved, |z| ≤ 5.
4. **Gym integration**: `check_env` passes with `extra_features=("logit_flow_z",)`.
5. **Training A/B**: `scripts/train.py` (SB3 PPO / PyTorch) with a strictly chronological
   market split (`chronological_split`, eval = most recent 20% of markets by end_date,
   no shuffling across time). Baseline (no extras) vs `logit_flow_z`, identical seeds and
   budgets; compare eval episode return and per-step Sharpe on the held-out markets.
