# Daily feature plan, 2026-12-21 (run 2): `range_noise_ratio`

## 0. Historical context (STATE 1 findings)

There are 30 registered features. Apart from the six equity indicators (`sma_close`,
`log_return_momentum`, `rsi`, `macd`, `bollinger_bands`, `atr`) and
`chaikin_money_flow`, every feature added since 2026-11-25 is a
**directional** statistic in logit space: momentum, flow or VWAP deviation.
`logit_momentum_z` has been implemented 5 times, and the VWAP and flow variants
about 8 times. All 14 evaluations ended with "do not merge", and all of them
ran on synthetic data, because `huggingface.co` is blocked (403 again today).

What has not been tried: **the shape of volatility.** No feature
compares *intrabar* (range-based) variance with *inter-bar* (close-to-close)
variance. The env exposes raw `hl_range` and `rv` per bar, but it has no
trailing ratio that tells the policy whether price is *churning* or *travelling*.
Today's feature is in a new family (a volatility-structure ratio), not another
directional z-score.

## 1. Mathematical formula

For bar *t* with high `H_t`, low `L_t` and close `C_t` (all already clipped to
[1e-6, 1−1e-6] by the loader), W = 24 and min_periods = 8:

    P_t   = (ln H_t − ln L_t)² / (4 ln 2)          Parkinson (1980) per-bar variance
    r_t   = ln C_t − ln C_{t−1}                      close-to-close log return
    σ²_P  = rolling_mean_W(P)_t                      trailing only
    σ²_C  = rolling_mean_W(r²)_t                     trailing only, zero-mean estimator
    NR_t  = ln( (σ²_P + δ) / (σ²_C + δ) ),   δ = 1e-10
    out_t = clip(NR_t, −5, 5)  as float32

Imputation: before `min_periods` bars and in fully idle windows (both variances
0), `NR` is NaN or undefined. Forward-fill, which carries only information already
known, then fill with 0, which is neutral and means "range and drift agree".

The log ratio is scale-free, so it needs no z-scoring step and no global
moments. Every statistic is a `.rolling(W)` over `history_df`.

## 2. Theoretical edge (alpha)

- If prices follow a pure diffusion, E[P] = E[r²] and NR ≈ 0.
- **NR ≫ 0 (churning):** bars have wide ranges but closes don't travel.
  Liquidity providers are being crossed back and forth around a stable
  consensus, so mean reversion is likely and directional bets are expensive
  after fees.
- **NR ≪ 0 (travelling):** closes move more than intrabar ranges suggest.
  This means information-driven jumps between bars (news, resolution-relevant
  events), so trends are likely to continue.
- The feature works as a **regime gate** for the directional features that
  already exist. It is orthogonal by construction: it has no sign, so it
  says nothing about direction.

## 3. Validation strategy

1. Unit and leakage tests (`tests/test_range_noise_ratio.py`):
   - Truncation invariance: the value at t from `history[:t+1]` equals the value from the full history.
   - Future shock: perturbing bars ≥ t leaves values < t bit-identical.
   - Shifted target: appending `close.shift(-1)` as a column leaves the feature unchanged.
   - No NaN or inf, |x| ≤ 5, float32, idle market gives 0, and the sign is correct on
     planted churn and travel regimes.
   - Gymnasium: `check_env` passes, and `reset()`/`step()` windows have shape `(lookback, 8)`.
2. Chronological split: `training.splits.chronological_split` on `end_date`,
   newest 20 % held out, no shuffling.
3. Bounded A/B with `scripts/train.py` (real SB3 PPO on PyTorch): baseline against
   `--extra-features range_noise_ratio`, with 2 seeds and the same timesteps. Evaluate
   out of sample with `scripts/ab_eval.py` (return, per-episode Sharpe, rank IC).
