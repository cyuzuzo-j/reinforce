# Plan, 2026-12-26: `deadline_decay`

## 0. What has been tried

`main` registers over 30 features, all built from price and volume. Unmerged branches add a
variance clock, a 7-day channel, a path-consistency ratio, 24-bar taker imbalance and taker
size skew. None was recommended for the defaults, and the last four runs failed their
validation gate. **No feature has used the time left in hours.** The policy sees the time left
only as a share of the scheduled life, so 3 days left of 6 looks like 20 days left of 40.

The last report asks to pause RL A/Bs until an edge after costs is visible in a simple
regression. This run includes that check (section 3), next to the A/B.

## 1. Formula

Markets ask "will X happen by date D?". If X arrives at a constant rate and has not
happened by t, a fair price p_t falls to 1 - (1 - p_t)^s after 24 more quiet hours:

    h_t   = hours from the close of bar t to the deadline, at least 0
    s_t   = max(h_t - 24, 0) / h_t                    (0 when h_t = 0)
    out_t = p_t - [1 - (1 - p_t)^s_t] = (1 - p_t)^s_t - (1 - p_t)

- `out_t` is the price fall due in 24 hours if nothing happens, in price units, from 0 to 1.
- p_t is the close of bar t. h_t uses the end of bar t and the deadline, both known at t.
- There is no window, so no warm-up. Prices are already forward-filled inside a market.
- The 24-hour horizon matches the IC target. It will not be changed after seeing results.

**The deadline is read from the question text**, not from `end_date`. The dataset's
`end_date` often differs from the deadline in the question, and for some markets that
resolved YES it is the day of the event. It would leak. The question is public from creation.

## 2. Expected edge

Hypothesis: **negative** relation with later returns. In a fair market the decay is exactly
offset by the chance of a jump to 1. If YES holders anchor on yesterday's price and
overpay for exciting events, the decay is larger than the jumps, and more so where more is
due. The other side is the retail YES buyer. It could persist because shorting YES (buying
NO) at 95 cents ties up capital for a few cents.

Rival explanation: prices already include it, so the relation is zero.

**Known limit.** The env can only buy YES. If the hypothesis is right, the agent can avoid
losses with it but cannot collect the decay. A flat agent does as well.

## 3. Validation

**Data.** SII-WANGZJ/Polymarket_data release 2026-12-24,
`scripts/build_deadline_sample_20261226.py`: resolved markets whose question gives a
"by" or "before" date 7 to 45 days after creation, first outcome "Yes", at least 50 trades
in the first 32 hours, at least 33 bars.

| Split | Created from | Deadline by |
|---|---|---|
| Dev: train + validation | 2024-12-01 | 2026-03-31 |
| Test, scored once | 2026-04-08 | 2026-12-22 |

`chronological_split` (`--eval-frac 0.2`) separates train from validation and purges markets
that overlap in time. The gap before test is 8 days. Events in dev, or scored on
the 2026-12-24 and 2026-12-25 test splits, are removed from test. This market type has not been studied
separately before, but the dev period has been used by four earlier runs. While choosing
the data I saw the overall share of YES outcomes by quarter (20 to 46 %) and nothing else.

**A/B.** `scripts/train.py`, seeds 0 to 4, 120,000 steps, 4 envs, `--n-steps 1024`,
`--initial-cash 1 --half-spread 0.005 --no-idle-fills`. Arms differ only by
`--extra-features deadline_decay`. Final model scored. 0.5 cents is the median half-spread
measured by the last run, and it is charged in training **and** scoring. Yesterday's setting
trained without a spread, which its report rated a serious flaw. Scoring is repeated at
1 cent as a sensitivity check.

**Validation gate.** Partial rank IC with the 24-hour return
`close_{t+24} - open_{t+1}`. If the market has ended by t+24, the payoff replaces the close, so
the settlement jump is included. Earlier runs left it out. Controls: price,
p(1-p), 1/8/32/168-bar log-odds returns, share of scheduled life left. Also on prices with the
bid-ask bounce removed. Secondary: the same with log hours left as a control.

**Edge check.** Linear regressions of that return on the controls, with and without the
feature, fitted on train. Trade when the forecast exceeds 1.2 cents (round trip), YES only,
and separately YES or NO. Report the net return on validation.

**Test metrics.** Mean return per market, Sharpe across markets, annualised Sharpe of the
equal-weight daily portfolio. Intervals are 95 % and resample whole events. The spread
across seeds is reported too, because five seeds cannot resolve small gaps.

## 4. Rejection rule (fixed before training)

Reject for the default observation set if **any** holds:
1. Validation partial IC is not negative with its interval below 0, on raw **and** on
   bounce-adjusted prices.
2. The test difference in mean return (candidate minus baseline, seeds averaged) has an
   interval that includes 0 or lies below it.
3. The candidate's cross-market Sharpe beats the baseline's in fewer than 4 of 5 seeds.

If fewer than 3 of 5 baseline seeds trade in at least 20 % of test markets, the A/B is also
reported as uninformative. Training runs whatever rule 1 says.
