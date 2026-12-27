# Plan, 2026-12-27: `event_sum_gap`

## 0. What has been tried

`main` registers over 30 price and volume features. Unmerged branches add a variance clock,
a 7-day channel, a path-consistency ratio, 24-bar taker imbalance, taker size skew and
deadline decay. None was recommended. **Every one of them reads a single market.** The
2026-12-23 report suggested sibling markets of the same event, and nobody has tried them.
The 2026-12-26 report showed that a rank IC gate can pass on fair prices, so this plan gates
on mean returns after costs.

## 1. Formula

In a `neg_risk` event exactly one listed outcome pays 1, so fair YES prices sum to 1.

    S_t   = sum over siblings j of q_{j,t}       q = last trade price of j before the end of bar t
    age_t = bars since the last trade of the market traded least recently, own market included
    out_t = clip(1 - p_t - S_t, -0.5, 0.5) * 2^(-age_t / 24)         p_t = close of bar t

- Siblings are the event's markets created before the end of bar t. If one of them has not
  traded yet, the sum is unknown and `out_t = 0`.
- Positive means this YES is cheap against its siblings.
- 0 means "no evidence of a gap". Old quotes shrink to the same value on purpose, so
  a missing quote and a stale quote are treated alike. The 24-bar half-life will not be tuned.

## 2. Expected edge

Hypothesis: **positive** relation with later returns. Traders who follow one outcome leave
stale orders in it when a sibling moves. The agent takes the other side of those orders. It could
persist because closing the gap needs a fill in every leg, each with its own spread.
The env can only buy YES, and here a buy signal exists.

Rival explanations: the gap closes through the siblings and not through this market, or it
is smaller than the spread, or it only reflects last prints on the bid or ask.

## 3. Validation

**Data.** SII-WANGZJ/Polymarket_data 2026-12-24, `scripts/build_event_sample_20261227.py`.
Events with `neg_risk`, 3 to 30 markets and 7 to 45 days of scheduled life. One market per
event is traded, drawn at random before looking at trades. It needs 20 trades in its first 32
hours and 33 bars. Siblings are kept whatever their outcome.

| Split | Created from | Ended by | Events at most |
|---|---|---|---|
| Dev: train + validation | 2025-12-01 | 2026-03-31 | 900 |
| Test, scored once | 2026-10-01 | 2026-12-22 | 600 |

`chronological_split` (`--eval-frac 0.2`) purges markets that overlap validation. Six months
separate dev from test. Events with a market scored on an earlier test split are removed.

**Gate, on validation only.** Target: value 24 bars later (payoff if ended) minus the next open,
on bars whose next bar trades, because idle bars cannot be filled. Intervals are 95 % and
resample events.
- Slope in means of the target on the feature, with price, p(1-p), 1/8/32/168-bar log-odds
  returns and life left as controls.
- Net return of buying YES when a linear forecast fitted on train exceeds 1.2 cents.
- The same slope on simulated fair payoffs, which should be significant about 5 % of the time.

**A/B.** `scripts/train.py`, seeds 0 to 4, 120,000 steps, 4 envs, `--n-steps 1024
--initial-cash 1 --half-spread 0.005 --no-idle-fills`, final model. Arms differ only by
`--extra-features event_sum_gap`.

**Test metrics.** Mean return per market, Sharpe across markets, annualised Sharpe of the
daily portfolio, repeated at a 1 cent half-spread. The spread across seeds is reported too.

## 4. Rejection rule (fixed before any outcome was read)

Reject for the default observation set if **any** holds:
1. The validation slope is not positive with an interval above 0, **or** the forecast rule
   with the feature does not have a net return with an interval above 0.
2. The test gap in mean return (candidate minus baseline, seeds averaged) has an interval
   that includes 0 or lies below it.
3. The candidate's Sharpe across markets beats the baseline's in fewer than 4 of 5 seeds.

If fewer than 3 of 5 baseline seeds trade in at least 20 % of test markets, the A/B is also
reported as uninformative. Training runs whatever rule 1 says.
