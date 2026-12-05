# Daily Plan — 2026-12-05 — `logit_vwap_z`

## Historical context
Registered features before today: `sma_close` (10), `log_return_momentum` (5), `rsi` (14),
`macd` (12/26/9), `bollinger_bands` (20, 2σ), `atr` (14). All operate in raw price space and
ignore volume. No prior `experiment/*` branches exist. Observed defect: `macd`,
`bollinger_bands` and `atr` write columns whose names differ from their registry `name`, so
`spaces._extra_features_block` cannot select them via `EnvConfig.extra_features`.

## Proposed feature: Logit-space VWAP deviation, expanding-σ normalised

Let `p_t` be the YES close, `v_t` the USD volume of bar `t`, `ε = 1e-4`, `W = 24` bars.

1. Logit transform: `L_t = log(p̃_t / (1 − p̃_t))`, `p̃_t = clip(p_t, ε, 1 − ε)`.
2. Rolling volume-weighted logit anchor (trailing, inclusive of `t`):
   `A_t = Σ_{i=t−W+1..t} v_i L_i / Σ v_i`; if `Σ v_i = 0` fall back to the equal-weight
   rolling mean of `L`.
3. Deviation: `d_t = L_t − A_t`.
4. Causal scale: `σ_t = std(ΔL_1 … ΔL_t)` via `.expanding(min_periods=W)`.
5. Feature: `z_t = clip(d_t / σ_t, −5, 5)`. Warm-up NaNs → forward fill → 0.

## Informational edge (alpha)
* Polymarket prices are probabilities; a 2¢ move at p=0.97 carries far more information than
  at p=0.50. Logit space makes deviations comparable across the price range, which raw-price
  indicators (SMA, Bollinger) cannot.
* Thin-book prediction markets show transient price dislocations on low volume that revert
  toward where volume actually traded. Anchoring to VWAP (not SMA) separates "price moved
  where money traded" (informed, low reversion) from "price printed away from the money"
  (noise, high reversion).
* Expanding-σ normalisation keeps the scale causal and comparable across markets of very
  different volatility.

## Validation strategy
1. **Prefix invariance / leakage proof:** feature value at bar `t` computed from the full
   history must equal the value computed from `history[:t+1]`, for every `t`.
2. **Future-perturbation test:** randomise all bars after `t` (price and volume); values
   `≤ t` must be bit-identical.
3. **Shifted-target test:** correlation analysis uses `target_t = L_{t+1} − L_t`
   (forward-shifted); asserts that the feature at `t` is computed without reference to
   `target` by checking invariance under `target` permutation of the future.
4. **Gymnasium integration:** `check_env` with `extra_features=("logit_vwap_z",)`; shape of
   `obs["window"]` grows by 1 on both `reset()` and `step()`.
5. **Training:** chronological market split (`training.splits.chronological_split`, no
   shuffling) → PPO via `scripts/train.py` baseline vs. `--extra-features logit_vwap_z`,
   identical seed and budget; compare eval mean reward / episode returns / Sharpe.
