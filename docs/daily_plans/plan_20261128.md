# Daily Feature Plan — 2026-11-28

## 0. Historical context (INITIATION findings)

Registered features in `polymarket_gym/features/` (identical on `main` and `origin/feat/polymarket-gym`):

| name | technique | hyper-params |
|---|---|---|
| `sma_close` | rolling mean of raw close | window=10 |
| `log_return_momentum` | rolling sum of log returns of **price** | lookback=5 |
| `rsi` | Wilder-style RSI (SMA variant), /100 | window=14 |
| `macd` (`macd_line`,`macd_signal`) | EMA(12)-EMA(26), signal 9, / close | 12/26/9 |
| `bollinger_bands` | SMA ± 2σ, / close | 20, 2.0 |
| `atr` | mean true range, / close | 14 |

No `experiment/feature-eng-*` branches exist yet; no training telemetry has been committed.
Observations:

* Every existing feature treats the price as an unbounded equity price. Polymarket YES prices are
  **probabilities in (0,1)**. A 1-cent move at p=0.50 and at p=0.97 carry very different
  information (the latter is ~6x larger in log-odds). None of the existing features handle this.
* None of the features are volatility-*standardised*; momentum magnitudes are not comparable across
  markets with different regimes. Volume is only used inside the window-local z-score in `spaces.py`.
* None use volume **signed** by price direction (order-flow proxy).

Neither technique below duplicates any existing technique or hyper-parameter.

## 1. Proposed features

### 1.1 `logit_momentum_z` — volatility-standardised log-odds momentum

Let `p_t` be the bar close, `ε = 1e-4`.

    x_t   = logit(clip(p_t, ε, 1-ε)) = ln(p_t / (1 - p_t))
    d_t   = x_t - x_{t-1}                       (d_0 := 0)
    M_t   = Σ_{i=0}^{k-1} d_{t-i}               rolling(window=k, min_periods=1).sum()
    σ_t   = std(d_{t-w+1..t})                   rolling(window=w, min_periods=m).std()
    z_t   = clip( M_t / (σ_t · √k + δ), -5, 5 )

Hyper-parameters: `k = 8`, `w = 48`, `m = 8`, `δ = 1e-6`.
Imputation: σ undefined during warm-up → z is NaN → forward-fill → 0.0 (neutral).

### 1.2 `signed_flow_z` — causally standardised signed-volume order-flow imbalance

    s_t   = sign(p_t - p_{t-1})                 (0 on flat bars, 0 at t=0)
    f_t   = s_t · ln(1 + volume_usd_t)
    F_t   = Σ_{i=0}^{h-1} f_{t-i}               rolling(window=h, min_periods=1).sum()
    μ_t   = F.expanding(min_periods=n0).mean()  (uses F_0..F_t only)
    s²_t  = F.expanding(min_periods=n0).std()
    z_t   = clip( (F_t - μ_t) / (s_t + δ), -5, 5 )

Hyper-parameters: `h = 6`, `n0 = 12`, `δ = 1e-6`. Imputation: ffill → 0.0.

No global `.mean()`/`.std()` over the episode is used anywhere; only `rolling` / `expanding`.

## 2. Theoretical edge (alpha)

* **Logit momentum.** Prediction-market prices are bounded martingales under the risk-neutral
  measure; in log-odds space information arrival is closer to additive and homoscedastic
  (Bayesian updating of the odds ratio is multiplicative in odds ⇒ additive in logit).
  Standardising by recent logit volatility yields a t-statistic of the recent drift. Empirically,
  prediction markets under-react to news (slow information diffusion among retail participants),
  so a high |z| signals a news-driven repricing that continues for several bars. In raw price
  space the same signal is drowned out near the 0/1 bounds.
* **Signed flow.** Volume accompanying up-moves vs down-moves is a cheap Lee-Ready-style proxy for
  aggressive order flow. Persistent one-sided flow (z ≫ 0) indicates informed accumulation that
  the CLOB has not fully priced; the expanding normalisation makes this comparable across
  markets of very different liquidity without peeking at future volume.

## 3. Time-series validation strategy

1. **Prefix-invariance (look-ahead) test.** For every t in a random walk of 200 bars, compute
   the feature on `history[:t+1]` and compare to the feature computed on the full history at
   row t. Must be identical (to 1e-9). Any use of future data breaks this.
2. **Future-perturbation test.** Replace all bars after t with garbage (shuffled, scaled ×3);
   feature values at rows ≤ t must not change.
3. **Shifted-target test.** Construct a target `y_t = close_{t+1} - close_t` (shift(-1)).
   Inject a deliberately leaky feature (`shift(-1)`) and show the leakage test *detects it*
   (power check), and that the real features pass. Also check that the correlation between the
   feature and the *contemporaneous-future* target is not pathologically ≈1.
4. **Invariants.** No NaN/inf, bounded in [-5, 5], length == window length, output dtype float32.
5. **Gymnasium integration.** `check_env` with `extra_features=("logit_momentum_z","signed_flow_z")`,
   observation `window` shape `(lookback, 7 + 2)` on both `reset()` and `step()`.
6. **Training.** `scripts/train.py` with SB3 PPO (PyTorch) using the existing
   `chronological_split` (markets sorted by `end_date`, most recent 20% held out — no shuffling).
   Baseline run (no extra features) vs treatment run (both new features), identical seed and
   budget; compare eval mean reward, total return and per-episode Sharpe via `scripts/eval_stats.py`.
