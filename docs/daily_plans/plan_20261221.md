# Daily feature plan — 2026-12-21

## Historical context (STATE 1 findings)

| Feature (registered name) | Space | Hyper-params | Uses volume? |
|---|---|---|---|
| `log_return_momentum` | log price | lookback=5 | no |
| `rsi` | raw price | window=14 | no |
| `sma_close` | raw price | window=10 | no |
| `macd` | raw price / close | 12 / 26 / 9 | no |
| `bollinger_bands` | raw price / close | 20, 2σ | no |
| `atr` | raw price / close | 14 | no |

No `experiment/*` branches exist, so this is the first daily iteration. Every
tested indicator is an equity-style price oscillator computed in raw or log
price space. **Gaps:** (a) nothing uses the order-flow information in
`volume_usd`; (b) nothing respects the fact that a Polymarket YES price is a
probability bounded in (0, 1), where a 1¢ move at p=0.02 carries far more
information than at p=0.50.

## Proposed features (module `polymarket_gym/features/logit_flow.py`)

Let `p_t` be the bar close, `v_t` the bar USD volume, ε = 1e-4.

**1. `logit_vwap_z` — volume-weighted logit deviation (W = 24, Z = 168)**

    ℓ_t        = ln( p̃_t / (1 − p̃_t) ),   p̃_t = clip(p_t, ε, 1 − ε)
    VWAPℓ_t    = Σ_{i=t−W+1..t} v_i ℓ_i  /  Σ_{i=t−W+1..t} v_i
    d_t        = ℓ_t − VWAPℓ_t
    σ_t        = rolling_std(d, window=Z, min_periods=8)   (trailing only)
    z_t        = clip( d_t / max(σ_t, 1e-6), −5, 5 )

**2. `signed_flow_imbalance` — tick-rule flow imbalance (W = 12)**

    s_t   = sign(ℓ_t − ℓ_{t−1})        (tick rule; 0 for unchanged bars)
    FI_t  = Σ_{i=t−W+1..t} s_i v_i  /  Σ_{i=t−W+1..t} v_i   ∈ [−1, 1]

Both are bounded, scale-free, and computed exclusively with `.rolling()`
windows over `history_df` — no global `.mean()/.std()`.

**NaN / imputation policy:** zero-volume windows make the VWAP denominator 0
→ NaN. We forward-fill (carry the last valid causal value — information
already known) then fill remaining warm-up NaNs with 0 (neutral: "at
consensus" / "balanced flow").

## Theoretical edge (alpha)

* **Logit space** linearises the probability manifold: log-odds increments
  approximate Bayesian evidence updates, so deviations are comparable across
  markets priced at 5¢ and 50¢. Raw-price indicators (SMA, BB) are
  heteroscedastic in p and systematically mis-scale tail markets.
* **VWAP deviation** separates *thin-print* moves (price moves far from where
  money actually traded → likely to mean-revert) from *consensus* moves.
* **Signed flow imbalance** is a proxy for informed order flow (Kyle 1985;
  Easley/López de Prado VPIN family). Persistent one-sided dollar flow ahead
  of resolution news should predict continuation — the opposite sign of
  regime from feature 1, giving the policy a mean-reversion vs momentum
  disambiguator.

## Validation strategy

1. **Prefix invariance (look-ahead proof):** for every t, the feature value
   computed from `history[:t+1]` must equal the value at t computed from the
   full history. Equivalent to f being a causal (adapted) process.
2. **Future-perturbation test:** randomly perturb all bars after t (price and
   volume); values ≤ t must be bit-identical.
3. **Shifted-target test:** build target `y_t = logit return t→t+1`
   (`shift(-1)`). Assert the feature column contains no copy of y (|corr| with
   y vs. with the lagged y is not degenerate, and feature ≠ y element-wise),
   and that appending y as an extra column of `history_df` does not change the
   feature.
4. **In-transform asserts:** no NaN/inf, bounds respected, row count preserved.
5. **Chronological split only:** `training/splits.chronological_split` sorts
   markets by `end_date` and holds out the latest 20 %; no shuffling across
   time. Within an episode the env is strictly sequential.
6. **Bounded A/B training run** via `scripts/train.py`: baseline
   (`--extra-features` empty) vs. treatment
   (`logit_vwap_z signed_flow_imbalance`), same seed, same timesteps,
   compare final eval reward & per-episode Sharpe on the held-out markets.

**Data caveat:** the HuggingFace dataset host is blocked by this
environment's network policy, so the training run uses a synthetic
trades-parquet generated with a documented, seeded generator
(`scripts/make_synthetic_sample.py`). Results validate the pipeline, not the
alpha.
