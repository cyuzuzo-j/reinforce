# Daily Plan — 2026-11-29 — `logit_velocity_z`

## 0. Historical context (STATE 1 findings)

Registered features on `main` / `origin/feat/polymarket-gym` before today:

| name | technique | hyperparameters |
|---|---|---|
| `sma_close` | price SMA | window=10 |
| `log_return_momentum` | sum of log-price returns | lookback=5 |
| `rsi` | Wilder-style RSI (SMA variant) | window=14 |
| `macd` | EMA(12)-EMA(26), signal EMA(9), /price | 12/26/9 |
| `bollinger_bands` | SMA ± 2σ, /price | 20, 2.0 |
| `atr` | true range SMA, /price | 14 |

No `experiment/feature-eng-*` branches exist yet, so this is the first iteration.
All existing features work in **price space** (or log-price space). None of them
accounts for the fact that a Polymarket YES price is a bounded probability in (0, 1).

## 1. Mathematical formula

Let `p_t` be the bar close, clipped to `[ε, 1-ε]` with `ε = 1e-4`.

1. Log-odds: `ℓ_t = ln(p_t / (1 - p_t))`
2. One-bar log-odds increment: `d_t = ℓ_t - ℓ_{t-1}`
3. k-bar log-odds velocity: `V_t = ℓ_t - ℓ_{t-k}` (k = 6)
4. Causal volatility of the increments over a **trailing** window W = 48:
   `σ_t = std(d_{t-W+1..t})` with `min_periods = 8`. Before the rolling estimate
   is available it falls back to an **expanding** std (`min_periods = 2`).
   No global/episode-wide statistic is ever used.
5. Feature: `z_t = clip( V_t / (σ_t · √k + δ), -5, 5 )`, with `δ = 1e-6`.

NaN imputation: forward-fill (carries the last valid causal value), then zero-fill
(warm-up bars carry "no signal").

## 2. Theoretical informational edge (alpha)

* **Correct geometry.** Bayesian updating on independent evidence is additive in
  log-odds, so `ℓ` (not `p`, not `ln p`) is the space where information arrival
  is closest to homoskedastic. A 1¢ move at p=0.50 and a 1¢ move at p=0.97 carry
  very different evidence. `log_return_momentum` (in `ln p`) under-weights moves in
  YES-favourite markets and over-weights them in longshots.
* **Cross-market comparability.** Dividing by trailing increment volatility makes the
  signal a dimensionless "number of σ's of drift", comparable between sleepy and
  hyperactive markets. The CNN therefore does not have to learn per-market scale.
* **Hypothesised edge:** slow diffusion of information among retail participants
  produces short-horizon positive autocorrelation of log-odds increments
  (momentum). A large `|z|` flags a news-driven trend the agent can ride.

## 3. Time-series validation strategy

1. **Prefix-invariance (no look-ahead):** computing the feature on `history[:t]` must
   give exactly the same value at bar t as computing it on the full history.
2. **Future-perturbation test:** replacing all bars after t with random garbage must
   leave feature values ≤ t bit-identical.
3. **Shifted-target leakage test:** on an i.i.d. log-odds random walk the forward
   target `d_{t+1}` (`shift(-1)`) is independent of the past, so
   `|corr(z_t, d_{t+1})|` must be ≈ 0. A deliberately leaky control
   (feature built with `shift(-1)`) must give a large correlation, which shows the
   test can actually detect leakage.
4. **Chronological market split** via `chronological_split` (eval = latest 20% of
   markets by `end_date`). No shuffling across time.
5. **A/B training:** same seed and budget, baseline (no extras) vs
   `--extra-features logit_velocity_z`, through `scripts/train.py` (SB3 PPO / PyTorch).
   Compare deterministic eval episode returns and per-step Sharpe on the held-out
   (most recent) markets.

### Data caveat
The HuggingFace dataset is unreachable from this sandbox (egress proxy 403). Training
runs on a **synthetic** dataset in the exact `markets.parquet` / `quant_sample.parquet`
schema (`scripts/build_synthetic.py`). The generator mixes pure-random-walk markets
(null) with markets whose log-odds increments have AR(1) persistence (positive control).
Results only show that the pipeline works and that the feature can be exploited
*when* the hypothesised structure exists. They are not evidence of edge on real
Polymarket data.
