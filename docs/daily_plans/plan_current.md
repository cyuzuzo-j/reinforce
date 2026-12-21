# Daily Feature Plan — 2026-12-20: `logit_vwap_pressure`

## 0. Historical context (what is NOT being repeated)

| Registered feature | Space | Inputs | Hyper-params |
|---|---|---|---|
| `sma_close` | linear price | close | window=10 |
| `log_return_momentum` | log price | close | lookback=5 |
| `rsi` | linear Δprice | close | window=14 |
| `macd` | linear price | close | 12/26/9 EWM |
| `bollinger_bands` | linear price | close | 20, 2σ |
| `atr` | linear price | high/low/close | 14 |

Every existing feature is a transform of the *price path only*. None uses the
`volume_usd / volume_tokens` cross-ratio, and none works in **logit
(probability-odds) space**, which is the natural geometry of a bounded
binary-outcome price. Today's feature is a cross-feature ratio in a new space.

Side observation: `macd`, `bollinger_bands` and `atr` write columns whose names
differ from their registry `name`, so `spaces._extra_features_block` rejects
them. They are unusable through `--extra-features` today. Not fixed here (out of
scope, flagged in EVALUATION_README).

## 1. Mathematical definition

Per bar *t*, with ε = 1e-4:

1. Bar VWAP (YES-token units):
   `vwap_t = volume_usd_t / volume_tokens_t` if `volume_tokens_t > 0`, else NaN.
2. Clip into the open simplex: `p ↦ clip(p, ε, 1-ε)` for both `vwap_t` and `close_t`.
3. Logit gap ("pressure"):
   `d_t = logit(close_t) - logit(vwap_t)`, `logit(p) = ln(p / (1-p))`.
4. Imputation (explicit): empty bars have no VWAP → `d_t = NaN` → **set to 0**
   (no trades ⇒ no intrabar pressure; deliberately *not* forward-filled because
   carrying stale pressure into idle bars would fabricate signal).
5. Causal rolling standardisation (window W = 48, min_periods = 8):
   `z_t = (d_t - mean(d_{t-W+1..t})) / std(d_{t-W+1..t})`
   — only past and present bars; no global `.mean()`/`.std()`.
6. Post-processing: std < 1e-9 or warm-up NaN → forward-fill then 0-fill;
   finally clip to [-5, 5] and cast to float32.

Output column: `logit_vwap_pressure` (name == registry name, so the env accepts it).

## 2. Theoretical edge (alpha)

- `close > vwap` means the bar's volume-weighted trading happened *below* where
  the bar finished: late-bar buyers lifted price, i.e. aggressive buy-side
  order flow at the end of the bar. On thin prediction-market CLOBs, informed
  flow is persistent (Kyle 1985), so intrabar terminal pressure should carry
  short-horizon continuation in the next bar(s).
- Logit space: a 1¢ move at p=0.50 and at p=0.97 carry very different
  information. Logit differences equalise this, making the signal comparable
  across a market's lifetime and across markets.
- Rolling z-scoring adapts to each market's micro-structure regime (tick size,
  liquidity) without looking ahead.

## 3. Validation strategy

1. **Unit / leakage tests** (`tests/test_logit_vwap_pressure.py`):
   - *Truncation invariance*: feature at bar t computed on `history[:t+1]`
     equals feature at bar t computed on the full history → future bars cannot
     affect the past.
   - *Future-shock test*: perturbing all bars after t leaves values ≤ t unchanged.
   - *Shifted-target test*: correlation of the feature with a pure-noise
     future target shifted forward is ~0 and the feature is unchanged when the
     target column is appended.
   - NaN-free, bounded, correct shape, zero-volume bars → 0.
   - Env integration: `check_env` passes with the feature in `extra_features`;
     `reset()`/`step()` produce `(lookback, N_WINDOW_FEATURES+1)` windows.
2. **Chronological split** via existing `training.splits.chronological_split`
   (markets sorted by `end_date`, last 20 % held out; no shuffling).
3. **Bounded A/B training** via `scripts/train.py` (real SB3/PyTorch PPO):
   baseline (no extra features) vs. `--extra-features logit_vwap_pressure`,
   same seed, same timesteps. Compare eval mean reward, return and per-episode
   Sharpe on the held-out (later) markets.
