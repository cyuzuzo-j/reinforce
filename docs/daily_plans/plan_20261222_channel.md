# Plan, 2026-12-22 (second run): `logit_channel_position`

This is the first run on real Polymarket data. Every earlier run (2026-11-25 to
2026-12-22) used synthetic data because Hugging Face was blocked. Earlier plans are
kept as `plan_<date>.md`.

## 0. What has been tried

Trailing momentum, velocity, efficiency ratio, VWAP gap/pressure, signed flow, Chaikin
flow, Amihud, volume surprise, range/close variance ratio, and a variance-implied clock
(unmerged branch). Windows were 3 to 48 bars, plus one 168-bar normaliser. None was
recommended for merging. No range-extreme (channel) feature has been tested.

## 1. Formula

All terms are 1h bars of one market. Row t uses closes at bars t-167 ... t only.

```
l_t   = logit(clip(close_t, 0.005, 0.995))
hi_t  = max(l_{t-167..t})        min_periods = 24
lo_t  = min(l_{t-167..t})        min_periods = 24
out_t = (2 l_t - hi_t - lo_t) / max(hi_t - lo_t, 0.2)      in [-1, 1]
```

- +1 means the price is at its 7-day high, -1 at its 7-day low.
- The 0.2 floor (about 5 cents at p = 0.5) pulls quiet markets smoothly towards 0
  instead of turning one-tick moves into +-1.
- Warm-up rows (< 24 bars) are 0. That is also the mid-channel value, but both mean
  the same to the hypothesis: no predicted drift.
- Closes, not highs and lows, set the channel, so a single stray print matters less.

The policy sees 32 bars. This feature summarises 168, so it carries information the
network cannot derive from its other inputs.

## 2. Expected edge

Hypothesis: **positive** drift after prices near the 7-day high, negative near the low.
Traders anchor on the recent range (George and Hwang's 52-week-high effect), so news that
pushes the price to an extreme is under-reacted to. The other side is holders who take
profit at the top of the range, and resting limit orders left at old levels. It could persist
because hourly moves in small markets are worth too little to attract large arbitrageurs.
The rival explanation is overreaction or bid-ask bounce, which gives the opposite sign.

## 3. Validation

**Data.** SII-WANGZJ/Polymarket_data, release v2026-12-14,
`scripts/build_real_sample_20261222.py`. Binary markets, volume >= $10k, 200 to 1000 hourly
bars, at least one trade per bar on average, one market per event.

| Split | First trade from | End date before | Markets |
|---|---|---|---|
| Train | 2024-01-02 | 2025-03-01 | 400 |
| Validation | 2025-03-08 | 2025-06-01 | 100 |
| Test | 2025-06-08 | 2025-10-01 | 200 |

Splits do not overlap in calendar time and have a 7-day embargo, equal to the longest
feature window. Selecting on volume, bar count and trade count uses hindsight. It affects
both arms equally but makes absolute returns untrustworthy.

**Clock leak.** `time_to_resolution_frac` counts down to the last trade, which nobody
knows live (found by the previous run). Leaving it in would break the leakage rules, so
both arms zero it through a new opt-in flag, `--mask-clock`. The default is unchanged.

**Training.** `scripts/train.py`, seeds 0 to 4, 200,000 steps, 4 envs, `--n-steps 1024`,
`--initial-cash 1` (the previous run found that this helps the critic), fee 10 bps, other
settings default. The arms differ only by `--extra-features logit_channel_position`. The
final model is scored, not the best checkpoint, because that is picked on 3 episodes.

**Metrics.** On validation: rank IC against `close_{t+24} - open_{t+1}`, the price
change available after acting at t. The partial IC controls for close, 1h, 8h and 32h
logit returns, and the same channel computed on 32 bars. On test, once: mean return per market, Sharpe
across markets, and Sharpe of the equal-weight daily portfolio, at 10 bps and at 100 bps.
Intervals are 95 % and resample whole markets.

**Power.** Binary payoffs give per-market returns a spread near 100 %, so 200 markets
will miss any edge below roughly 10 percentage points per market.

## 4. Rejection rule (fixed before training)

Reject for the default observation set if **any** of these holds:

1. The validation partial IC is not positive with a 95 % interval above 0.
2. The test difference in mean return (candidate minus baseline, seeds averaged) has an
   interval that includes 0 or lies below it.
3. The candidate's cross-market Sharpe beats the baseline's in fewer than 4 of 5 seeds.

Training runs whatever the outcome of rule 1. Parameters will not change after results.
