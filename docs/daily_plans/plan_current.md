# Plan, 2027-01-01: `series_bias`

## 0. What has been tried

`main` registers over 30 price and volume features. Unmerged branches add a variance clock, a 7-day
channel, a path-consistency ratio, taker imbalance, taker size skew, deadline decay, two
sibling-price features, two wallet-flow features and open-position gains. None was recommended.
Every one reads the market's own trades, its siblings or its wallets. None asks **how earlier
editions of the same question were priced**. About half of the non-weather markets belong to a series
with at least 3 earlier events, such as "Bitcoin above X on <date>" or "Elon Musk # tweets".

## 1. Formula

Series = event title in lower case, with numbers, months and weekdays replaced by placeholders.
For a market m created at c (rounded down to the hour):

    J     = markets of the same series, in other events, whose scheduled end is in [c - 90 days, c),
            first traded at least 32 h before c, with at least 20 trades in their first 32 h, and
            whose last price before c is at most 0.05 or at least 0.95 (they look decided)
    p_j   = last price of j in its first 32 h      v_j = last price of j before c
    B_m   = sum_J (v_j - p_j) / (sum_J p_j (1 - p_j) + 25)
    out_t = B_m * close_t * (1 - close_t)

- B uses only trades before m existed. The official payoff of j is never read. `close_t` is the close of bar t.
- To first order B is the log-odds shift that would have corrected the past prices. `out_t` turns it into
  a price change for this market, so a slope of **+1** is what the hypothesis predicts.
- 25 is 1/0.2^2: a prior that series differ by about 0.2 in log-odds. 0 means "no evidence", which is
  the right neutral value for a series without history. Neither 25 nor the 90 days will be changed.

## 2. Expected edge

**Positive** relation with later returns. The same crowd returns to each edition and buys the exciting
outcomes, so a bias in one edition should come back in the next. On the other side are
casual YES buyers (or NO buyers). It could persist because correcting it ties up capital until the
payoff for a few cents, and because it is invisible inside a single market.

Rival explanations: a past "bias" is only the past trend of the underlying (all Bitcoin strikes win
together), market makers have learned it already, or it is the general favourite-longshot effect
(price and p(1-p) are controls).

## 3. Validation

**Data.** SII-WANGZJ/Polymarket_data, release 2026-12-24. Scheduled life 2 to 120 days. Weather, "up or
down" and match questions are excluded by text. A market needs at least 3 earlier events in its
series (from listing metadata), 20 trades in its first 32 hours and 33 bars. Closed markets within
1 cent of a payoff are snapped to it. Events with a market scored in an earlier test split are
removed from both splits.

| Split | Created from | Scheduled end before |
|---|---|---|
| Dev: train + validation | 2026-05-01 | 2026-10-01 |
| Test, scored once | 2026-10-01 | 2026-12-22 |

Dev ends before the first test market is created. Validation = created from 2026-08-01. Train = scheduled
to end before 2026-08-01, so the two do not overlap in time.

**Gate.** One row per market in the full pool (at most 10 per event), not only the A/B sample. Entry: the open of the
first traded bar after the 32nd. Target: payoff minus entry, because a pricing bias is only
settled at the payoff. Secondary: value 24 bars after entry.
- Slope on the feature. Controls: price, p(1-p), log-odds change since listing, life left, taker
  imbalance. Two 95 % intervals: resampling events, and resampling whole series.
- Net return of buying YES when a linear forecast fitted on train exceeds the round trip of 1.2 cents
  (an upper bound: settlement is free). Also without the feature.
- Simulated fair payoffs, as a check of the gate itself. Share of the feature that controls explain.
- Power: whether an effect of +1 would be visible.

**A/B.** `scripts/train.py`, seeds 0 to 4, 120,000 steps, 4 envs, `--n-steps 1024 --initial-cash 1
--half-spread 0.005 --no-idle-fills`, final model. At most 1,500 dev and 800 test markets, 3 per event and 40
per series. `chronological_split` with `--eval-frac 0.3`. The arms differ only by `--extra-features series_bias`.

**Test metrics.** The gate slope on the test pool, mean return per market, Sharpe across markets, annualised Sharpe
of the daily portfolio, spread across seeds. One planned repeat refuses fills in bars under 100 dollars.

## 4. Rejection rule (fixed before any trade was downloaded)

Reject for the default observation set if **any** holds:
1. On validation, the slope to the payoff does not have both intervals above 0, **or** the forecast rule with
   the feature does not have a net return with an interval above 0, **or** the controls explain over 90 %.
2. The test gap in mean return (candidate minus baseline, seeds averaged) has an interval that
   includes 0 or lies below it, at the main settings or in the 100-dollar repeat.
3. The candidate wins in fewer than 4 of 5 seeds. A win needs a higher Sharpe across markets **and**
   trades in at least 20 % of test markets.

If fewer than 3 of 5 baseline seeds trade in at least 20 % of test markets, the A/B is also reported
as uninformative. Training still runs because the task requires it.
