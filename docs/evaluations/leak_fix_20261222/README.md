# Look-ahead leak fixes, first run on real data (2026-12-22)

Data: 400 real Polymarket markets, release `2026-12-14`, built with
`python scripts/build_sample.py --out data`. Created from January 2024, scheduled to
end before 30 September 2025, scheduled life 7 to 120 days.

## What leaked and what changed

| Leak | Size on real data | Fix |
|---|---|---|
| `time_to_resolution_frac` counted down to the last trade | 43 % of markets stop trading more than 24 h before their scheduled end | Counts down to the scheduled end date |
| Train and eval overlapped in time | 110 of 320 training markets were still live after the first eval market opened | Overlapping markets are purged; split is now 299 / 80, 21 purged |
| Markets were sampled by lifetime volume | Not measured | Random sample, then a check on trades in the first 32 hours |
| Minimum of 64 bars selected on survival | 227 more markets dropped than with 33 bars (574 vs. 347, of 1,228) | Minimum is `lookback + 1` = 33 |
| `reset()` info contained the outcome | Policies never saw `info` | Removed |

Same-second trades now also keep their on-chain order. That was non-determinism, not a leak.

`tests/test_no_lookahead.py` covers the environment and checks that all registered
features are causal; every feature passed. The clock and outcome tests fail on the old code.

**Is the scheduled end date itself safe?** It appears to be. In a pool of 3,405 markets,
about 5 % have an end date within one hour of the last trade. The dataset does not record
edits to `end_date`, so a small number of later changes cannot be ruled out.

## Did the clock leak inflate results?

PPO, no extra features, 100k steps, 3 seeds, `--initial-cash 1`, 80 held-out markets.
Only the clock differs between arms.

| Arm | Mean return per seed | Episode Sharpe per seed |
|---|---|---|
| Fixed clock | 43 / 17 / 8 % | -0.19 / 0.07 / -0.23 |
| Leaky clock | 0 / -3 / 3 % | -0.13 / -0.06 / -0.01 |
| Buy and hold | 42 % [-45, 148], median -100 % | -0.25 |

- Leaky minus fixed: return -23 pp [-57, 6], Sharpe +0.05 [-0.09, 0.18]. Not significant.
- The leaky models scored with the fixed clock, as they would run live, did not get
  significantly worse either. PPO was not measurably exploiting the leak at this length.
  A stronger agent could.
- **The positive returns are not evidence of an edge.** A few longshots drive them: one
  market returned 23x in fixed seed 0. Average Sharpe is about zero or negative.

## `implied_resolution_clock` on real data

The earlier evaluation failed this feature on synthetic data. On real held-out markets it
passes the same criterion:

| Target | Partial IC | With 32-bar volatility means as extra controls |
|---|---|---|
| Forward variance, 8 bars | -0.45 [-0.53, -0.34] | -0.12 [-0.22, -0.04] |
| Bars actually left | +0.48 [0.34, 0.57] | +0.33 [0.16, 0.43] |

Most of the first number is ordinary volatility (correlation -0.73 with a 32-bar mean of
`hl_range`). The bounce correction still adds nothing. The feature was **not** retrained in
RL on real data, so it stays opt-in.

## Still open

- Checkpoints trained before this change saw a different clock and should be retrained.
- Earlier reports used the leaky clock and synthetic data, so they should not be relied on.
- Fills assume the next bar's first trade price with no spread or size limit. All-in
  longshot trades are therefore optimistic.
- Only resolved markets with a clean YES or NO outcome are sampled.
- `info["n_bars"]` remains for evaluation loops. It is unknown live and must not reach a policy.
