# Plan, 2026-12-24: `taker_imbalance`

## 0. What has been tried

`main` registers over 25 features: momentum, velocity, RSI/MACD, VWAP gaps, tick-rule
signed flow, Chaikin flow, Amihud, volume surprise and range/close variance. Unmerged
branches add a variance-implied clock, a 7-day channel position and a path-consistency
ratio. No evaluation recommended merging one. The last two, on real data, had a validation
partial IC of zero, and the last report advised leaving the price path.

Every earlier flow feature guessed trade direction from price changes. Several reports
asked for the true aggressor side. The dataset has it (`side`), and nobody has used it.
Checked on one row group (2025-08): for consecutive prints of opposite side within 2
minutes, BUY prints higher in 81 % of pairs, so `side` is the taker's direction.

The last report also suggested sibling markets. That is not done here, because the
leakage rules forbid state crossing between markets.

## 1. Formula

All terms are 1h bars of one market. Row t uses trades in bars t-23 .. t only.

    net_t = tokens bought by takers - tokens sold by takers, in bar t (YES view)
    vol_t = all tokens traded in bar t
    out_t = sum_24(net)_t / (sum_24(vol)_t + 200)          in (-1, 1)

- Buying NO counts as selling YES. Tokens treat both sides alike; dollars would not.
- 24 bars is one daily cycle. The 200 tokens are a fixed prior that pulls thin histories
  to 0, so 0 correctly means "no evidence of pressure" in warm-up and idle periods.
- Neither value will be changed after seeing results.

## 2. Expected edge

Hypothesis: **negative** relation with later returns. Takers pay for immediacy and, on
prediction markets, often buy for entertainment or on stale news. Makers absorb the flow
and are paid when the price drifts back. The agent would avoid or leave YES after heavy
taker buying and enter after heavy selling. The other side is the impatient taker. It
could persist because making markets needs capital locked until settlement.
Rival explanations: informed takers (positive sign), or efficient quotes (zero).

**Known trap.** After taker buying, the next print is likely at the ask, and a later print
may be at the bid. That bounce alone gives a negative IC that nobody can earn. So the gate
must also hold on bounce-adjusted prices (section 3).

## 3. Validation

**Data.** SII-WANGZJ/Polymarket_data release 2026-12-23 through `scripts/build_sample.py`:
random resolved markets, scheduled life 7 to 45 days, activity checked in the first 32
hours only. This release corrects block times before December 2025.

| Split | Created from | Scheduled end by | Markets (at most) |
|---|---|---|---|
| Dev: train + validation | 2025-06-01 | 2026-03-31 | 600 |
| Test, scored once | 2026-04-08 | 2026-08-31 | 400 |

`chronological_split` (`--eval-frac 0.2`) separates train from validation and purges
markets that overlap in time. The gap before test is 8 days, longer than the 1-day window.
Dev includes the test periods of the two previous runs. The new test period is unused.

**Both arms** use the leak fix (e1319f0) and the strict fills of the previous run: 1 cent
half-spread plus 10 bps per fill, and no fill in bars without trades.

**Training.** `scripts/train.py`, seeds 0 to 4, 120,000 steps, 4 envs, `--n-steps 1024`,
`--initial-cash 1`. Arms differ only by `--extra-features taker_imbalance`. The final
model is scored.

**Metrics**
- Validation rank IC with `close_{t+24} - open_{t+1}`. The partial IC controls for price,
  1/8/32/168-bar log-odds returns and tick-rule flow over the same 24 bars.
- The same with both prices moved to the mid: price minus h for a taker buy, plus h for a
  taker sell, where h is half the market's median gap between opposite-side prints within
  2 minutes (full-sample, used only in this diagnostic).
- Test, once: mean return per market, Sharpe across markets, annualised Sharpe of the
  equal-weight daily portfolio. Intervals are 95 % and resample whole events.

**Power.** Per-market returns spread widely, so 400 markets will miss an edge below
several percentage points. The IC is the sharper test.

## 4. Rejection rule (fixed before training)

Reject for the default observation set if **any** holds:
1. Validation partial IC at 24 bars is not negative with its interval below 0, on raw
   **and** on bounce-adjusted prices.
2. The test difference in mean return (candidate minus baseline, seeds averaged) has an
   interval that includes 0 or lies below it.
3. The candidate's cross-market Sharpe beats the baseline's in fewer than 4 of 5 seeds.

Training runs whatever rule 1 says.
