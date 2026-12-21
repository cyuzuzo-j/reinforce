# Evaluation — `experiment/feature-eng-2026-12-21`

**Verdict from the reviewer: do not merge the features into the default
observation set.** Merge the test-helper fix and the tooling only. Reasons
below.

## 1. Context & overview

Every feature tested before this branch (`log_return_momentum`, `rsi`, `sma_close`,
`macd`, `bollinger_bands`, `atr`) is an equity-style price oscillator, and none
of them uses volume. This branch adds two volume-aware features computed in
log-odds space, in `polymarket_gym/features/logit_flow.py`, registered with `@register`:

| Name | Formula | Range |
|---|---|---|
| `logit_vwap_z` | ℓ_t = logit(clip(p_t, 1e-4, 1−1e-4)); d_t = ℓ_t − Σ_{24} v·ℓ / Σ_{24} v; z_t = clip(d_t / rolling_std_{168, min 8}(d), ±5) | [−5, 5] |
| `signed_flow_imbalance` | FI_t = Σ_{12} sign(Δℓ)·v / Σ_{12} v | [−1, 1] |

All statistics are trailing `.rolling()` windows over `history_df`. When a window has zero volume the denominator is empty. Those values are forward-filled and the warm-up is then filled with 0, as the comments in the code explain.

**Leakage proofs (all pass):**

- **Prefix invariance:** f(history[:t+1])[t] equals f(history)[t] for all 300 t.
- **Future perturbation:** randomising every bar after t leaves all values up to t bit-identical.
- **Shifted target:** appending `y = Δℓ.shift(-1)` as a column changes nothing, and f does not reproduce y.

**Other changes:**

- `tests/test_features.py`: `_fresh_registry` reset the wrong `_discovered` flag and re-imported `registry`, which emptied the registry. This caused 4 failures before this branch. It is fixed in its own commit.
- `scripts/make_synthetic_sample.py`: the HuggingFace dataset is blocked by this environment's network policy. This script generates seeded synthetic data. Price and volume are generated independently.
- `scripts/backtest_eval.py`: deterministic backtest on the chronological hold-out.

Test suite: **57 passed**. Every file this branch adds passes ruff and flake8 cleanly. `ruff check polymarket_gym/features` still reports 6 older warnings in `__init__.py`, `registry.py`, `rsi.py`, `trend.py` and `volatility.py` (import order, `__all__` sorting). They are left for a separate cleanup.

## 2. Metrics

**Setup:**

- **Data:** 40 synthetic markets, 1h bars, about 113 steps per episode.
- **Split:** `chronological_split` by `end_date`, giving 32 train and 8 eval markets. No shuffling.
- **Training:** SB3 PPO on PyTorch, 60k timesteps, 4 envs, `n_steps=512`.
- **Seeds:** 0 and 1, for both baseline and treatment.

### Held-out backtest (one deterministic episode per eval market)

| Run | Mean return | Hit rate | Per-step Sharpe | Action switches / mkt |
|---|---|---|---|---|
| base s0 | 0.00 % | 0 % | 0.000 | 6.75 |
| base s1 | +1.62 % | 12.5 % | 0.015 | 1.25 |
| treat s0 | 0.00 % | 0 % | 0.000 | 1.75 |
| treat s1 | 0.00 % | 0 % | 0.000 | 0.00 |

"Action switches" counts changes of action, including no-op sells while flat. It does not count fills.

### Eval reward during training (`EvalCallback`, every 10k steps)

| Run | Eval reward at 10k → 60k |
|---|---|
| base s0 | −1000, −665, 0, 0, 0, 0 |
| base s1 | 0, 0, 0, 0, 0, −99 |
| treat s0 | 0 at every eval |
| treat s1 | 0 at every eval |

**Reading:** all four policies converged to staying flat. The reward is raw dollar P&L on an all-in position, and binary resolution can wipe out the whole $1000. That variance teaches PPO to never hold a position. **These results do not show whether the features help or hurt.** The one non-zero Sharpe (base s1) comes from a single market.

### Offline information coefficient

This is the Spearman correlation of each feature with the next-bar change in log-odds, using the same chronological split.

| Feature | IC train (n = 4576) | IC eval (n = 1144) |
|---|---|---|
| `logit_vwap_z` | 0.036 | 0.029 |
| `signed_flow_imbalance` | 0.017 | 0.015 |
| `rsi` (existing) | 0.028 | 0.041 |
| `log_return_momentum` (existing) | 0.005 | −0.000 |

One standard error at the eval sample size is about 1/√1144 ≈ 0.030. **No feature is significant on the hold-out.**

### Collinearity (Spearman ρ)

| Pair | ρ |
|---|---|
| `logit_vwap_z` vs `rsi` | **0.88** |
| `logit_vwap_z` vs `log_return_momentum` | 0.64 |
| `signed_flow_imbalance` vs `rsi` | 0.63 |
| `logit_vwap_z` vs `signed_flow_imbalance` | 0.58 |

### Throughput

The treatment ran at **131 fps**, against **810 fps** for the baseline, a 6.2× slowdown.

## 3. Adversarial pleading: the case against merging

Working backwards from the outcome (RCoT): which market would make these features lose money?

1. **Resolution-cliff markets.** Suppose a market drifts toward 0.97 on steady flow, then resolves NO on a single news print.
   - In log-odds the last move is huge, but `logit_vwap_z` divides it by a 168-bar σ that was estimated during the calm drift. The feature saturates at +5 one bar too late.
   - `signed_flow_imbalance` reads +1 the whole way up. It tells the agent to stay long into the cliff.
   - The flow-is-informed thesis (Kyle/VPIN) assumes informed traders are hidden among noise traders. On Polymarket, resolution information arrives as **public discrete news**, not as flow. So the feature buys the most when the tail risk is highest.

2. **Tick rule on prediction markets.** `sign(Δℓ)` gives the direction of the last price, not of the aggressor. Bars with no trades carry the price forward, which gives sign 0. A single 5¢ print on $3 of volume therefore flips the sign of a whole bar's dollar volume. Without real aggressor-side data from the CLOB, FI is a noisy re-encoding of the sign of momentum. That explains its ρ of 0.63 with `rsi`.

3. **Redundant dimensions.**
   - `logit_vwap_z` has ρ = 0.88 with `rsi`: it is mostly RSI in a different coordinate system.
   - Adding two columns to a 32 × 7 window adds 64 inputs to a CNN or MLP extractor for close to zero new information. With about 32 training markets that is a direct overfitting risk.
   - The out-of-sample IC is inside one standard error.

4. **Non-stationarity of the normaliser.**
   - The 168-bar σ window is longer than most episodes here (about 113 bars) and longer than many real markets.
   - For most of an episode the z-score uses an expanding σ estimated from a handful of bars. With `min_periods=8` it is poorly estimated, and clipping to ±5 hides that.
   - Near p → 0 or 1, `clip(1e-4)` caps |ℓ| at about 9.2. Prints at 0.999 and 0.9999 therefore look identical, a regime change the feature cannot see.

5. **Cost.** A 6× throughput regression is a real cost in a project that trains remotely on RunPod. The cause is the existing design of `spaces._extra_features_block`, which rebuilds a DataFrame of the full history and recomputes every rolling window at each `step()`, so an episode costs O(T²). These features make that cost worse instead of fixing it.

6. **Evidence quality.** Every number above comes from synthetic data, because the real dataset could not be reached. The synthetic generator draws volume independently of price, so by construction it **cannot** show any volume-based alpha. A positive result would have been suspicious. The neutral result is uninformative.

**Bottom line:** the code is correct and causal, but the empirical case for these features is absent and the main feature is about 88 % redundant with RSI. Keep the module in the registry, where it is opt-in only via `--extra-features`. Do not add it to any default config.

## 4. Next steps, based strictly on this run's telemetry

1. **Fix reward collapse before testing more features.** Every arm converged to staying flat, so no feature A/B can be read. Options:
   - Log-return or percentage-of-PV reward.
   - Fractional position sizing.
   - An entropy schedule.
   - Settlement-risk-aware reward scaling.
2. **Get the real data.** Allow `huggingface.co` in the environment's network policy, or pre-stage `data/*.parquet`. Then repeat the IC table on real markets.
3. **Make features incremental.** Cache per-episode feature state in `spaces._extra_features_block`, or precompute features once per episode on `reset()`, which is still causal because each value only uses data up to its row. This removes the O(T²) cost.
4. **Prune instead of adding.** Run partial IC of `logit_vwap_z` given `rsi`. If the residual IC is about 0, drop one of the two.
5. **Replace the tick rule** with aggressor side from the trades table, if the dataset has it. Shorten `z_window` to at most 48 so it fits inside an episode.
