# Plan, 2026-12-23: `path_consistency`

The plan this file replaces is kept as `plan_20261220.md`.

## 0. What has been tried

Over 30 features are registered: momentum, velocity, efficiency ratio (16 bars), VWAP
gaps, signed flow (12 bars, volume-weighted), Chaikin flow, Amihud, volume surprise and
range/close variance. Unmerged branches add a variance-implied clock and a 7-day
channel position. No evaluation recommended merging one. Only the last two saw real data.
No feature has measured whether a move came from many small steps or a few jumps.

## 1. Formula

All terms are 1h bars of one market. Row t uses closes at bars t-168 ... t only.

    p_t   = clip(close_t, 0.005, 0.995)
    d_t   = p_t - p_{t-1}                         (first bar: no step)
    up_t  = count(d >  0.0005) over bars t-167 .. t
    dn_t  = count(d < -0.0005) over bars t-167 .. t
    out_t = (up_t - dn_t) / (up_t + dn_t + 10)    in (-1, 1)

- Size is ignored on purpose. One 30-cent jump counts as one step, so a jump and a
  grind of equal size give very different values.
- The 10 is a fixed prior that pulls short or idle histories towards 0. It makes 0
  correct for warm-up: there is no evidence of direction yet.
- 0.0005 is half the finest tick, so rounding in the data is not counted as a step.
  (Edited before any result: the first draft used log-odds, but the sign of a change
  is the same in either space.)
- Bid-ask bounce alternates in sign, so it mostly cancels.
- The network sees 32 bars and this summarises 168, so it is new information.

## 2. Expected edge

Da, Gurun and Warachka (2014, "Frog in the Pan"): investors notice jumps but under-react to
information that arrives in small pieces. Hypothesis: **positive** drift after a
consistent path, at a given size of past move. The other side is resting limit orders
left at old levels and holders who see no headline to act on. It could persist because
each step is about the size of the spread, too small to be worth trading alone.
Rival explanation: markets heading to NO tick down steadily as time runs out. If that
decay is priced, the feature predicts nothing.

## 3. Validation

**Data.** Real trades, SII-WANGZJ/Polymarket_data release 2026-12-14, through
`scripts/build_sample.py`: random resolved markets, scheduled life 7 to 45 days,
activity checked only in the first 32 hours.

| Split | Created from | Scheduled end by | Markets (at most) |
|---|---|---|---|
| Dev: train + validation | 2024-06-01 | 2025-09-30 | 500 |
| Test, scored once | 2025-10-08 | 2026-03-31 | 300 |

`chronological_split` with `--eval-frac 0.2` separates train from validation and purges
markets that overlap in time. Dev and test are at least 7 days apart, which is the feature
window. The 2025-06 to 2025-09 period was the test period of the previous run, so here it
is development data. No experiment has used the new test period.

**Two changes outside the feature, applied to both arms**
1. The leak fix from `claude/sweet-lamport-3cd518` (clock, split, sampling), cherry-picked.
   The leakage rules cannot be met without it.
2. New opt-in execution settings, off by default: no fill in bars without a trade, and
   a spread of one tick (0.01) paid on each side. The previous run traced about 95 % of
   simulated profit to fills nobody could get.

Check on the fills: a random policy must lose money on validation under these settings.

**Training.** `scripts/train.py`, seeds 0 to 4, 120,000 steps, 4 envs, `--n-steps 1024`,
`--initial-cash 1`, fee 10 bps plus the spread. Arms differ only by
`--extra-features path_consistency`. The final model is scored.

**Metrics**
- Validation: rank IC with `close_{t+24} - open_{t+1}`. The partial IC controls for
  price, 1/8/32/168-bar logit returns and the 32-bar version of the feature.
- Test, once: mean return per market, Sharpe across markets, annualised Sharpe of the
  equal-weight daily portfolio. Intervals are 95 % and resample whole events, since
  markets of one event move together.

**Power.** Per-market returns have a spread near 100 %, so 300 markets will miss an
edge below roughly 10 percentage points.

## 4. Rejection rule (fixed before training)

Reject for the default observation set if **any** holds:
1. The validation partial IC at 24 bars is not positive with its interval above 0.
2. The test difference in mean return (candidate minus baseline, seeds averaged) has an
   interval that includes 0 or lies below it.
3. The candidate's cross-market Sharpe beats the baseline's in fewer than 4 of 5 seeds.

Training runs whatever rule 1 says. Parameters will not change after seeing results.
