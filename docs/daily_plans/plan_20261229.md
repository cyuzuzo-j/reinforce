# Plan, 2026-12-29: `repeat_taker_flow`

## 0. What has been tried

`main` registers over 30 price and volume features. Unmerged branches add a variance clock, a
7-day channel, a path-consistency ratio, `taker_imbalance` (all taker flow, 24 bars),
`taker_size_skew`, `deadline_decay`, `event_sum_gap` and `sibling_catchup`. None was
recommended. No feature has used **who** traded. The dataset has the taker's wallet.

The 2026-12-25 report names order splitting as an unfixed weakness: one trader who works a
large order over hours looks like many small ones. This feature looks for that trader.

Dropped idea: opening flow (buying YES or NO) against closing flow. `taker_direction` in
`trades.parquet` contradicts the taker's own order in 82 % of 31,935 fills checked
(`results_20261229/taker_label_check.txt`), so the two cannot be told apart.

## 1. Formula

    n(w, b) = YES tokens bought minus sold by taker wallet w in bar b
    R_b     = sum of n(w, b) over wallets with a net of the same sign in any of bars b-24 .. b-1
    out_t   = sum(R, bars t-23 .. t) / (sum(volume_tokens, bars t-23 .. t) + 200)

- Row t uses trades up to the end of bar t, and none earlier than bar t-47.
- Range -1 to 1. Positive: wallets that keep coming back are buying YES.
- 0 means "no evidence of repeated flow", so it is also right for warm-up and idle windows.
- 24 bars and 200 tokens are the values `taker_imbalance` used. They will not be changed.

## 2. Expected edge

Hypothesis: **positive** relation with later returns. A trader with an information advantage
splits the order to hide it and limit impact (Kyle 1985), so repeated same-side buying should
continue and the price should follow. One-off trades are mostly noise. On the other side are
makers who quote by price and do not track wallets. It could persist because wallets are
visible only on-chain and thin books make splitting necessary.

Rival explanations: repeated flow comes from bots and hedgers without a view (zero), or the
price has already moved with it (zero or negative after controls).

## 3. Validation

**Data.** SII-WANGZJ/Polymarket_data, release 2026-12-24. Random markets, one per event, drawn
before trades are read. Scheduled life 7 to 45 days, at least 50 trades in the first 32 hours,
at least 33 bars. Closed markets within 1 cent of a payoff are snapped to it (fix of
2026-12-28). Every event with a market scored on an earlier real-data test split since
2026-12-24 is removed from both splits (2,323 markets).

| Split | Created from | Scheduled end before | Markets at most |
|---|---|---|---|
| Dev: train + validation | 2026-06-01 | 2026-10-01 | 1200 |
| Test, scored once | 2026-10-01 | 2026-12-22 | 600 |

`chronological_split` (`--eval-frac 0.2`) makes validation the markets that start last, and
drops train markets that overlap it. Dev and test cannot overlap, and the last dev market
is scheduled to end before the first test market is created, so no further embargo is used.
Three earlier runs scored other markets from the test months.

**Gate, on validation only.** Target: value 24 bars later (payoff if ended) minus the next open,
on bars whose next bar trades. Intervals are 95 % and resample markets.
- Slope in means on the feature. Controls: price, p(1-p), 1/8/32/168-bar log-odds changes,
  life left, and `taker_imbalance` with the same window and prior.
- Net return of buying YES when a linear forecast fitted on train exceeds 1.2 cents.
- The same slope on simulated fair payoffs, as a check of the gate itself.

**A/B.** `scripts/train.py`, seeds 0 to 4, 120,000 steps, 4 envs, `--n-steps 1024
--initial-cash 1 --half-spread 0.005 --no-idle-fills`, final model. The arms differ only by
`--extra-features repeat_taker_flow`. The baseline is the default observation set.

**Test metrics.** Mean return per market, Sharpe across markets, annualised Sharpe of the daily
portfolio, with the spread across seeds. One planned repeat refuses fills in bars that trade
less than 100 dollars.

## 4. Rejection rule (fixed before any trade was downloaded)

Reject for the default observation set if **any** holds:
1. The validation slope is not positive with an interval above 0, **or** the forecast rule with
   the feature does not have a net return with an interval above 0.
2. The test gap in mean return (candidate minus baseline, seeds averaged) has an interval that
   includes 0 or lies below it, at the main settings or in the 100-dollar repeat.
3. The candidate wins in fewer than 4 of 5 seeds. A win needs a higher Sharpe across markets
   **and** trades in at least 20 % of test markets. The second part is new: yesterday four
   policies "won" by never trading.

If fewer than 3 of 5 baseline seeds trade in at least 20 % of test markets, the A/B is also
reported as uninformative. That is likely, as it happened in each of the last three runs. Training
still runs, because the task requires it, but the gate carries most of the evidence.
