# Daily feature-engineering plan — 2026-12-13

## Historical context
Registered on `main`: `sma_close`(w=10), `log_return_momentum`(lb=5), `rsi`(14),
`macd`(12/26/9), `bollinger_bands`(20, 2σ), `atr`(14). All are price-only, operate in
raw/log price space and none apply causal z-normalisation. No volume-aware feature and
no logit-space feature has been tested. No prior `experiment/*` branches exist.

## Proposed features (both registered via `@register` in `polymarket_gym/features/`)

### 1. `chaikin_money_flow` (window w = 20)
Close-location value per bar:

    CLV_t = ((C_t - L_t) - (H_t - C_t)) / (H_t - L_t),   CLV_t := 0 if H_t - L_t < eps

    CMF_t = Σ_{i=t-w+1..t} CLV_i · V_i  /  Σ_{i=t-w+1..t} V_i,   V = volume_usd

Bounded in [-1, 1]; set to 0 when rolling volume is 0 (no information ⇒ neutral).

### 2. `logit_momentum_z` (lookback k = 8, min_periods m = 24)
Polymarket prices are probabilities, so log-returns are asymmetric near 0/1. Work in
log-odds space:

    ℓ_t   = log(p_t / (1 - p_t)),  p clipped to [1e-4, 1 - 1e-4]
    Δℓ_t  = ℓ_t - ℓ_{t-1}
    M_t   = Σ_{i=t-k+1..t} Δℓ_i            (rolling log-odds momentum)
    σ_t   = sqrt(expanding_mean_{≤t}(Δℓ²))  (causal, zero-mean RMS, min_periods = m)
    Z_t   = clip( M_t / (σ_t · sqrt(k)), -5, 5 )

Normalisation uses only `.expanding()` statistics on data ≤ t. No global mean/std.

## Theoretical edge (alpha)
* CMF: where in the bar range trades close, weighted by money traded, proxies informed
  order-flow pressure. On thin prediction markets, informed traders move the close to
  one side of the range with outsized USD volume before the mid re-prices.
* Logit momentum Z: news diffuses gradually in prediction markets; momentum measured
  in log-odds is comparable across a 0.05 market and a 0.50 market, and normalising by
  the market's own causal volatility makes it a signal-to-noise ratio rather than a
  raw level, which a conv policy can share across markets.

## Validation strategy
1. Unit tests: (a) look-ahead test — compute the feature on a prefix history and on the
   full history and assert prefix values are identical (future bars cannot change the
   past); (b) target-shift test — corrupt all bars after t and assert features ≤ t
   unchanged; (c) bounds and NaN-free assertions; (d) env `check_env` with the new
   features in `extra_features`.
2. Chronological market split (`training/splits.chronological_split`, eval = latest 20 %
   by `end_date`), no shuffling across time.
3. Bounded PPO run via `scripts/train.py`, baseline (no extra features) vs. treatment
   (`chaikin_money_flow logit_momentum_z`), same seed/timesteps. Compare eval mean
   episode reward and per-episode Sharpe of step rewards.
