# Daily Feature Plan — 2026-12-16

## Historical context (STATE 1 summary)

Registered features at start of day (`polymarket_gym/features/`):

| name | space | hyper-params | normalisation |
|---|---|---|---|
| `sma_close` | raw price | window=10 | none (price level) |
| `log_return_momentum` | log price | lookback=5 | none |
| `rsi` | raw price | window=14 | bounded [0,1] |
| `macd` | raw price | 12/26/9 EWM | / close |
| `bollinger_bands` | raw price | 20, 2σ | / close |
| `atr` | raw price | 14 | / close |

No `experiment/feature-eng-*` branch exists yet; this is the first iteration.
Gap: **every** existing feature works in raw- or log-price space. Polymarket YES prices
are probabilities bounded in (0,1); a 1¢ move at p=0.50 and at p=0.98 carry wildly
different information, and none of the existing momentum signals are scaled by the
local volatility regime.

## Proposed feature: `logit_momentum_z`

Let ε = 1e-4, k = 6 (momentum horizon), n = 48 (vol window), m = 12 (min periods).

1. Log-odds: ℓ_t = ln( p̃_t / (1 − p̃_t) ),  p̃_t = clip(p_t, ε, 1 − ε)
2. Log-odds return: r_t = ℓ_t − ℓ_{t−1}
3. k-bar momentum: M_t = Σ_{i=0}^{k−1} r_{t−i} = ℓ_t − ℓ_{t−k}
4. Trailing (causal) volatility: σ_t = std( r_{t−n+1..t} ),  `rolling(n, min_periods=m)`
5. Feature: z_t = clip( M_t / (σ_t·√k + δ), −5, 5 ),  δ = 1e-6

z_t is a time-series momentum **t-statistic in log-odds space** — a cross-feature ratio of
momentum to its own trailing noise level.

NaN policy: warm-up rows with < m observations have undefined σ → z is NaN → forward-fill
(carry last valid causal value), then zero-fill (no information = neutral signal).

## Theoretical edge (alpha)

* **Bounded-support correction.** Under the logit map, a binary-outcome price diffusing as
  a martingale in probability becomes approximately homoscedastic; raw-price momentum is
  mechanically compressed near 0/1, so the agent cannot compare signals across price levels.
* **Regime normalisation.** Dividing by trailing σ separates "a large move in a quiet
  market" (likely information arrival → continuation / under-reaction, a documented
  prediction-market anomaly) from "a large move in a noisy market" (likely noise → no edge).
* **Scale-free.** z is dimensionless and clipped, so the Conv1d extractor sees a
  well-conditioned input without any global (look-ahead) scaling.

Not a duplicate: `log_return_momentum` uses ln(p) (not logit), k=5, and no volatility
normalisation.

## Time-series validation strategy

1. **Prefix invariance (no look-ahead).** For every t, the feature computed on
   `history[:t+1]` equals the feature at row t computed on full history.
2. **Future-shock test.** Corrupt all closes after t (×random noise); the feature values at
   rows ≤ t must be bit-identical.
3. **Forward-target shift test.** On a pure random walk in logit space, the feature must
   be ~uncorrelated with the *forward* return r_{t+1} (|ρ| < 0.1), while being strongly
   correlated with the *contemporaneous* momentum — proving it encodes the past, not the
   shifted target.
4. **Training.** `scripts/train.py` PPO with `chronological_split` (markets sorted by
   `end_date`, most recent 20 % held out — no shuffling). Run baseline (no extra features)
   vs `--extra-features logit_momentum_z` with identical seed / budget, compare eval
   episode return and per-step Sharpe from the eval monitor.
