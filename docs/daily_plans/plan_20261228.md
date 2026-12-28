# Plan, 2026-12-28: `sibling_catchup`

## 0. What has been tried

`main` registers over 30 price and volume features. Unmerged branches add a variance clock,
a 7-day channel, a path-consistency ratio, taker imbalance, taker size skew, deadline decay
and `event_sum_gap`. None was recommended. `event_sum_gap` is the only one that reads other
markets. It measures the *level* of the mispricing, and its gaps closed through the siblings
(+7.0 of 9.5 cents) rather than through the traded market (+1.1). Its report suggests testing
the opposite case: the siblings have **already moved since this market last traded**. That
is this experiment. It is a different variable, not a retuned gap.

## 1. Formula

    L_t   = time of this market's last trade before the end of bar t
    q_j(x) = price of sibling j's last trade strictly before time x
    out_t = clip(-sum_j [q_j(end of bar t) - q_j(L_t)], -0.5, 0.5)

- `j` runs over siblings that had traded before `L_t`. For the others the change is unknown,
  so they add 0.
- Positive means the siblings fell after our last trade, so this YES should rise.
- 0 means "no news since our last trade". That is also the neutral value for missing data.
- There is no window, decay or other parameter to tune. The cap is the one `event_sum_gap` used.

## 2. Expected edge

Hypothesis: **positive** relation with later returns. Fair YES prices in a `neg_risk` event
sum to 1, so news that moves the siblings must move this market. The other side of the trade
is whoever left a resting order here and watches a different outcome. It could persist because
these markets are small and there are many of them.

Main rival explanation: the first trade after the siblings move already prints at the new
level. Then the catch-up is real but belongs to whoever placed that trade, and an agent that
fills at the next open gets nothing. The gate measures both parts (close to next open, and
next open onwards).

## 3. Validation

**Data.** SII-WANGZJ/Polymarket_data, release 2026-12-24, same sampler and filters as
yesterday. One market per `neg_risk` event is traded, drawn before looking at trades. Events
with a market scored on an earlier test split are removed.

| Split | Created from | Ended by | Events at most |
|---|---|---|---|
| Dev: train + validation | 2026-03-01 | 2026-06-30 | 900 |
| Test, scored once | 2026-07-01 | 2026-09-30 | 600 |

The hypothesis came from yesterday's dev (2025-12 to 2026-03) and test (2026-10 to 2026-12)
events, so neither is used again. Dev and test cannot overlap in time.
`chronological_split` (`--eval-frac 0.2`) also purges train markets that overlap validation.

**Amended before any feature result was read:** the first download kept only 301 dev events,
because the snapshot stores the last quote (`0.0005/0.9995`) instead of the payoff for most
markets that ended from mid-April to July 2026, and the sampler asked for exactly 0/1. Closed
markets within 1 cent of a payoff are now snapped to it. Among events snapped this way, 99.5
to 99.9 % have exactly one YES in each of those months, like the untouched ones.

**Gate, on validation only.** Target: value 24 bars later (payoff if ended) minus the next open,
on bars whose next bar trades. Intervals are 95 % and resample events.
- Slope in means on the feature, with yesterday's controls plus `event_sum_gap`.
- Net return of buying YES when a linear forecast fitted on train exceeds 1.2 cents.
- The same slope on simulated fair payoffs, as a check of the gate itself.

**A/B.** `scripts/train.py`, seeds 0 to 4, 120,000 steps, 4 envs, `--n-steps 1024
--initial-cash 1 --half-spread 0.005 --no-idle-fills`, final model. Arms differ only by
`--extra-features sibling_catchup`. `event_sum_gap` is in neither arm.

**Test metrics.** Mean return per market, Sharpe across markets, annualised Sharpe of the
daily portfolio, with the spread across seeds. One planned repeat refuses fills in bars that
trade less than 100 dollars, because a 0.39-dollar print decided yesterday's headline.

## 4. Rejection rule (fixed before any outcome was read)

Reject for the default observation set if **any** holds:
1. The validation slope is not positive with an interval above 0, **or** the forecast rule
   with the feature does not have a net return with an interval above 0.
2. The test gap in mean return (candidate minus baseline, seeds averaged) has an interval
   that includes 0 or lies below it, at the main settings or in the 100-dollar repeat.
3. The candidate's Sharpe across markets beats the baseline's in fewer than 4 of 5 seeds.

If fewer than 3 of 5 baseline seeds trade in at least 20 % of test markets, the A/B is also
reported as uninformative. Training runs whatever rule 1 says.
