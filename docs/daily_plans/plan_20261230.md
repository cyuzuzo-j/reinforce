# Plan, 2026-12-30: `informed_taker_flow`

## 0. What has been tried

`main` registers over 30 price and volume features. Unmerged branches add a variance clock, a
7-day channel, a path-consistency ratio, `taker_imbalance` (all taker flow, 24 bars),
`taker_size_skew`, `deadline_decay`, `event_sum_gap`, `sibling_catchup` and `repeat_taker_flow`.
None was recommended. The last one used wallets, but only asked whether a taker *comes back in
the same market*. No feature has asked whether a taker **was right before, in other markets**.

## 1. Formula

Skill, fixed before a market exists. Let M be the calendar month (UTC) in which the market was
created. For each taker wallet w, use all trades of months M-2 and M-1 in markets with a
scheduled life of at least 2 days, at prices from 0.05 to 0.95:

    pnl(w, m)  = sum over trades of sign * tokens * (last price of m before month M - trade price)
    r(w, e)    = sum of pnl(w, m) / sum of tokens, over the markets m of event e
    skilled(w) = at least 20 events, and mean(r) / (sd(r) / sqrt(number of events)) >= 2

Feature, for one market with bars b:

    S_b   = YES tokens bought minus sold by skilled takers in bar b
    out_t = sum(S, bars t-23 .. t) / (sum(volume_tokens, bars t-23 .. t) + 200)

- Skill uses trades before the first second of month M only, and last traded prices, never a
  stored resolution. The market itself cannot contribute, because it did not exist yet.
- Row t uses trades up to the end of bar t, and none earlier than bar t-23.
- Range -1 to 1. 0 means "no evidence of skilled flow", so it is right for warm-up and idle bars.
- 24 bars and 200 tokens are the values of `taker_imbalance`. 20 events and t >= 2 are round
  numbers. None will be changed.

## 2. Expected edge

Hypothesis: **positive** relation with later returns. If some takers know more, their record
shows it, and skill should persist for months. On the other side are makers who quote by price
and do not look up wallets. It could persist because the record takes a scan of the whole chain
to compute.

Rival explanations: the record is luck (about 2 % of skill-less wallets pass), the skill is speed
and is gone by the next bar, or the price already moved with the trade.

## 3. Validation

**Data.** SII-WANGZJ/Polymarket_data, release 2026-12-24. One random market per event, drawn before
trades are read. Scheduled life 2 to 120 days, at least 50 trades in the first 32 hours, at least
33 bars. Closed markets within 1 cent of a payoff are snapped to it. Every event with a market
scored on an earlier real-data test split since 2026-12-24 is removed (2,746 markets, yesterday's
423 included). The life range is wider than yesterday's because few unscored markets remain.

| Split | Created from | Scheduled end before | Markets at most |
|---|---|---|---|
| Dev: train + validation | 2026-06-01 | 2026-10-01 | 1500 |
| Test, scored once | 2026-10-01 | 2026-12-22 | 800 |

`chronological_split` with `--eval-frac 0.3` (more than the usual 0.2, for power) makes validation
the markets that start last, and drops train markets that overlap it. The last dev market is
scheduled to end before the first test market is created, so no further embargo is used. Dev
months were already used for selection on 2026-12-29, and four runs scored other markets from
the test months.

**Persistence check, on dev only.** Does a wallet's score in months M-2 and M-1 predict its result
in month M? It explains the outcome and does not decide it.

**Gate, on validation only.** Target: value 24 bars later (payoff if ended) minus the next open, on
bars whose next bar trades. Intervals are 95 % and resample markets.
- Slope in means on the feature. Controls: price, p(1-p), 1/8/32/168-bar log-odds changes, life
  left, and `taker_imbalance` with the same window and prior.
- Net return of buying YES when a linear forecast fitted on train exceeds 1.2 cents.
- The same slope on simulated fair payoffs, as a check of the gate itself.
- Placebo: the same feature built from wallets with at least 20 events and a t below 2.

**A/B.** `scripts/train.py`, seeds 0 to 4, 120,000 steps, 4 envs, `--n-steps 1024 --initial-cash 1
--half-spread 0.005 --no-idle-fills`, final model. The arms differ only by `--extra-features
informed_taker_flow`. The baseline is the default observation set.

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
as uninformative. Training still runs because the task requires it, but the gate carries most of
the evidence.
