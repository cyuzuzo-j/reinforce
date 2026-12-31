# Plan, 2026-12-31: `open_position_gain`

## 0. What has been tried

`main` registers over 30 price and volume features, among them rolling VWAP gaps (`logit_vwap_*`).
Unmerged branches add a variance clock, a 7-day channel, a path-consistency ratio, taker imbalance,
taker size skew, deadline decay, two sibling-price features and two wallet-flow features. None was
recommended. No feature has asked **at what price the positions still open were entered**.

## 1. Formula

For one market, over all trades up to the end of bar t, for every wallet w (taker or maker):

    B, S     = YES tokens bought and sold by w so far (selling YES and buying NO are the same here)
    n        = B - S
    c        = average price of w's buys if n > 0, of w's sales if n < 0
    H_t      = sum over w of |n|             C_t = sum over w of |n| * c
    out_t    = (close_t * H_t - C_t) / (H_t + 200)

- H, C and close all use trades with a time stamp before the end of bar t. Nothing else is used.
- Range -1 to 1. Positive: the price is above the entry of open positions, so YES holders sit on
  gains and NO holders on losses. 0 also means "no open positions", the right neutral value.
- 200 tokens is the prior of the earlier flow features. There is no window. Neither will be changed.
- Difference from a VWAP gap: closed positions (market makers, day traders) drop out.

## 2. Expected edge

Hypothesis: **positive** relation with later returns (the disposition effect, Grinblatt and Han
2005). Holders sell winners too early and keep losers. After good news YES holders take profits
and NO holders refuse to close, so the price rises too little at first and drifts later. On the
other side are those holders. It could persist because it is a habit, not an information gap, and
because entry prices must be rebuilt from every fill.

Rival explanations: it is only momentum or a VWAP gap (both are controls), or holding to the
payoff is so common here that nobody needs to sell.

## 3. Validation

**Data.** SII-WANGZJ/Polymarket_data, release 2026-12-24. Up to 3 random markets per event, drawn
before trades are read. Scheduled life 2 to 120 days. Yesterday 77 to 86 % of the sample was
weather, so temperature, "up or down" and sports match questions are excluded by their text, which
is known at listing. To keep enough markets, the activity filter is at least 20 trades (not 50) in
the first 32 hours. At least 33 bars. Closed markets within 1 cent of a payoff are snapped to it.
Every event with a market scored in the test split of a real-data run since 2026-12-24 is removed.

| Split | Created from | Scheduled end before | Markets at most |
|---|---|---|---|
| Dev: train + validation | 2026-05-01 | 2026-10-01 | 1500 |
| Test, scored once | 2026-10-01 | 2026-12-22 | 800 |

`chronological_split` with `--eval-frac 0.3` makes validation the markets that start last and drops
train markets that overlap it. Dev and test share no event. Dev ends before the first test market
is created, so no further embargo is used. Earlier runs used other markets from all these months.

**Gate, on validation only.** Target: value 24 bars later (payoff if ended) minus the next open, on
bars whose next bar trades. Intervals are 95 % and resample events.
- Slope in means on the feature. Controls: price, p(1-p), 1/8/32/168-bar log-odds changes, life
  left, 24-bar taker imbalance, and close minus the VWAP since listing.
- Net return of buying YES when a linear forecast fitted on train exceeds 1.2 cents.
- The same slope on simulated fair payoffs, as a check of the gate itself.
- Power: the effect of one standard deviation of the feature at the top of the interval.

**A/B.** `scripts/train.py`, seeds 0 to 4, 120,000 steps, 4 envs, `--n-steps 1024 --initial-cash 1
--half-spread 0.005 --no-idle-fills`, final model. The arms differ only by `--extra-features
open_position_gain`. The baseline is the default observation set.

**Test metrics.** Mean return per market, Sharpe across markets, annualised Sharpe of the daily
portfolio, with the spread across seeds. One planned repeat refuses fills in bars that trade less
than 100 dollars.

## 4. Rejection rule (fixed before any trade was downloaded)

Reject for the default observation set if **any** holds:
1. The validation slope does not have an interval above 0, **or** the forecast rule with the feature
   does not have a net return with an interval above 0.
2. The test gap in mean return (candidate minus baseline, seeds averaged) has an interval that
   includes 0 or lies below it, at the main settings or in the 100-dollar repeat.
3. The candidate wins in fewer than 4 of 5 seeds. A win needs a higher Sharpe across markets **and**
   trades in at least 20 % of test markets.

If fewer than 3 of 5 baseline seeds trade in at least 20 % of test markets, the A/B is also reported
as uninformative. Training still runs because the task requires it.
