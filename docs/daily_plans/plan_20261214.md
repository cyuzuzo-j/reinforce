# Daily feature plan — 2026-12-14

## Historical context (STATE 1 findings)

| Feature (registry name) | Hyper-params | Space | Added in |
|---|---|---|---|
| `sma_close` | window=10 | raw price | 9b43d9d |
| `log_return_momentum` | lookback=5 | log price | 9b43d9d |
| `rsi` | window=14 | raw price diff | 6bab844 |
| `macd` (cols `macd_line`, `macd_signal`) | 12/26/9 | raw price EMA | 6bab844 |
| `bollinger_bands` | 20, 2σ | raw price | 6bab844 |
| `atr` | 14 | raw price | 6bab844 |

No `experiment/feature-eng-*` branches exist yet; this is the first run.
Every prior feature is an equity-style indicator in **price** space. None
accounts for the bounded `[0, 1]` support of a prediction-market price,
and none uses traded volume. Note: `macd` and `bollinger_bands` emit column
names that differ from their registry name, so they cannot be used through
`EnvConfig.extra_features` (which looks up a column per name) — a latent bug,
not fixed today.

## Proposed features (new module `polymarket_gym/features/logit_flow.py`)

Let `p_t` be the bar close, `ε = 1e-4`, and

    L_t = logit(clip(p_t, ε, 1-ε)) = ln(p_t / (1 - p_t))
    r_t = L_t - L_{t-1}             (r_0 := 0)

### 1. `logit_return_z` (window `w = 24`, `min_periods = 6`)

    σ_t   = std(r_{t-w+1..t})       (rolling, causal, ddof=1)
    z_t   = clip(r_t / σ_t, -5, 5)

### 2. `logit_flow_imbalance` (flow window `k = 12`, vol window `w = 24`)

    ω_t   = ln(1 + volume_usd_t)
    D_t   = Σ_{j<k} ω_{t-j} r_{t-j} / Σ_{j<k} ω_{t-j}     (volume-weighted logit drift)
    F_t   = clip(D_t · sqrt(k) / σ_t, -5, 5)

All statistics are trailing (`.rolling`) windows; no global `.mean()/.std()`.
Imputation: warm-up NaNs (fewer than `min_periods` bars, or σ_t = 0 on a
flat market) are forward-filled then zero-filled — zero meaning "no signal".

## Theoretical edge (alpha)

1. **Bayesian additivity.** Under Bayes' rule, evidence updates the
   log-odds additively. A move 0.50→0.51 (Δlogit≈0.04) is much less
   information than 0.97→0.98 (Δlogit≈0.42). Price-space indicators
   (all six existing ones) systematically under-weight moves near the
   boundaries, which is exactly where Polymarket markets spend their last
   bars before resolution.
2. **Regime-relative scaling.** Dividing by trailing σ makes the signal
   comparable across markets with very different liquidity, so a single
   policy can share weights across markets.
3. **Informed-flow proxy.** Weighting logit returns by log-volume
   separates moves carried by size (likely informed) from thin-book
   flicker. `F_t` is a cross-feature (price × volume), complementary to
   `z_t` (price only).

## Validation strategy

1. **Causality proof (unit tests):** for every t, the feature computed on
   `history[:t+1]` must equal the feature computed on the full history at
   row t (prefix invariance).
2. **Future perturbation:** randomise every bar after t; all rows ≤ t must
   be byte-identical.
3. **Shifted-target leakage test:** construct the target `y_t = r_{t+1}`
   (target shifted forward). On a driftless random walk, `|corr(f_t, y_t)|`
   must be small, while a deliberately leaky control (`f` built from
   `r.shift(-1)`) must show `|corr| > 0.5` — proving the test has power.
4. **Chronological split RL run:** `scripts/train.py` with its built-in
   `chronological_split` (markets sorted by `end_date`, most recent 20 %
   held out — no shuffling). A/B: baseline (no extras) vs. treatment
   (`logit_return_z logit_flow_imbalance`), same seed and timesteps.
   Report eval episode return and per-episode Sharpe from the monitors.

### Known constraint
The agent proxy blocks `huggingface.co`, so the real SII-WANGZJ dataset
cannot be fetched. Validation runs on a synthetic dataset written in the
exact `MarketLoader` parquet schema (`scripts/build_synthetic.py`). The
generator is a logit random walk with a weak drift toward the eventual
outcome and volume *independent* of returns, so no signal is planted for
feature 2. Training numbers are therefore a pipeline smoke test, not evidence
of alpha.
