# Daily Plan — 2026-12-11 — Volume-Weighted Logit Flow Z-Score (`logit_flow_z`)

## 0. Historical context (STATE 1 summary)

| Existing feature | Module | Space | Hyper-params | Uses volume? | Normalisation |
|---|---|---|---|---|---|
| `log_return_momentum` | momentum.py | log price | lookback=5 | no | none |
| `rsi` | rsi.py | price | window=14 | no | /100 |
| `sma_close` | sma.py | price | window=10 | no | none (raw level) |
| `macd` | trend.py | price | 12/26/9 | no | / close |
| `bollinger_bands` | volatility.py | price | 20, 2σ | no | / close |
| `atr` | volatility.py | price | 14 | no | / close |

No `experiment/*` branches exist on the remote yet, so this is the first logged
feature-engineering experiment. Every current feature works in **price space**,
**ignores volume**, and uses either no normalisation or a division by the current
price. None of them use expanding-window statistics. Today's feature fills those
gaps and does not repeat any technique or hyper-parameter already in the registry.

## 1. Mathematical formula

Let `p_t ∈ (0,1)` be the YES close of bar `t` and `v_t ≥ 0` its USD volume.

1. **Logit transform** (clip with ε = 1e-4 to avoid ±∞):
   `ℓ_t = ln(p̃_t / (1 − p̃_t))`, where `p̃_t = clip(p_t, ε, 1 − ε)`
2. **Logit increment:** `Δℓ_t = ℓ_t − ℓ_{t−1}` (`Δℓ_0 := 0`)
3. **Volume-weighted logit flow** over a window of `W = 12` bars:
   `F_t = Σ_{k=0}^{W−1} v_{t−k}·Δℓ_{t−k} / (Σ_{k=0}^{W−1} v_{t−k} + δ)`, δ = 1e-9
4. **Causal expanding z-score** (expanding statistics only, `min_periods = 24`):
   `μ_t = mean(F_0..F_t)`, `σ_t = std(F_0..F_t)`,
   `z_t = clip((F_t − μ_t) / max(σ_t, 1e-9), −5, 5)`
5. **Imputation:** during warm-up (`t < 24`) or when `σ_t ≈ 0`, `z_t` is NaN.
   NaNs are forward-filled (carry the last valid causal value), and any NaN still
   left before the first valid value is filled with 0, the neutral value of a
   z-score.

Each output value depends only on `{(p_s, v_s) : s ≤ t}`. No global `.mean()` or
`.std()` is used.

## 2. Theoretical informational edge (alpha)

* **Bayesian additivity.** A Bayes-rational market updates log-odds additively:
  `ℓ_t = ℓ_{t−1} + log LR_t`. Price-space returns shrink information near 0 and 1
  (a 0.95→0.98 move is a log-likelihood ratio of about 0.95, while 0.50→0.53 is
  about 0.12). Logit increments measure information arrival on one comparable
  scale across the whole probability range, which existing price-space features
  cannot do.
* **Informed vs. noise flow.** Polymarket books are thin. Low-volume prints move
  price without much information behind them. Volume-weighting gives each move
  weight in proportion to the capital behind it, an approximation of the
  Kyle-lambda / informed-flow idea.
* **Cross-market comparability.** The expanding z-score puts all markets on a
  common scale while using only the market's own past. The policy's Conv1d
  then sees a stationary-ish input instead of raw levels (compare `sma_close`,
  which is a raw price level).

## 3. Time-series validation strategy

1. **Unit-level leakage proofs** (`tests/test_logit_flow.py`):
   * *Prefix invariance:* the feature computed on `history[:t+1]` equals the
     feature at row `t` computed on the full history, for every `t`.
   * *Forward-shift target test:* define `y_t = Δℓ_{t+1}` (the target shifted
     forward). Perturb every bar `> t` (which changes `y_t`). The feature at `≤ t`
     must not change. A deliberately leaky control (`shift(-1)`) must fail the
     same check, which shows the test can detect leakage.
   * Shape, NaN-free, and clip-bound assertions.
2. **Chronological market split:** `training/splits.chronological_split` sorts
   markets by `end_date` and keeps the latest 20% for evaluation. No shuffling.
3. **Bounded A/B training:** run `scripts/train.py` (SB3 PPO, PyTorch) with
   identical seeds and timesteps, (a) baseline and (b) `--extra-features logit_flow_z`.
   Compare deterministic out-of-sample episode returns and per-episode Sharpe on the
   held-out (latest) markets.
4. **Data caveat:** the Hugging Face dataset host is blocked by this
   environment's network policy, so validation uses a reproducible synthetic
   market generator (`scripts/build_synthetic.py`) in the exact `MarketLoader`
   schema. Its results test that the pipeline works, not that the alpha exists.
