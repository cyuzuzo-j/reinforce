# Plan, 2027-01-02: `combo_demand`

## 0. What has been tried

`main` registers over 30 price and volume features. Unmerged branches add a variance clock, a 7-day channel, a
path-consistency ratio, taker imbalance, taker size skew, deadline decay, two sibling-price features, two
wallet-flow features, open-position gains and the past bias of a question series. None was recommended.

All of them read trades in the market itself, its siblings or its series. None uses **Combos**: parlays that
pay only if several outcomes, in different markets, all happen. The table that lists their legs was first published in release
`v2026-12-24.1`. Match questions, where Combos trade most, were excluded from the last two runs.

Considered and dropped: a favourite-longshot correction that grows with days left. `end_date` is the "end /
resolution time" of the final snapshot, and the 2026-12-26 run found that it can encode the outcome.

## 1. Formula

    Y_b, N_b = number of Combos first traded in bar b with a leg that needs YES / NO in this market
    out_t    = sum(Y - N, bars t-23 .. t) / (sum(Y + N, bars t-23 .. t) + 10)

- Runs from -1 to 1. Positive means parlay buyers need YES. Row t uses Combos whose first fill is in a block up to
  the end of bar t. Lifetime fills and volume of a Combo are in the table too, but they are **not** used: they look ahead.
- The table gives a block, not a time. The time is that of the first trade in the downloaded data at or after that block,
  so it can only be late, never early.
- 10 pulls thin histories to 0, which correctly means "no evidence of demand". Neither 24 nor 10 will be changed.
- NaN (no Combo data for the sample) is an error, not a zero.

## 2. Expected edge

**Positive** relation with later returns. A parlay buyer's counterparty is short every leg and can hedge only by
buying the legs in their own order books. Hedging small legs takes time, and parlay demand may also
show opinions before the same crowd places single bets. The other side is a maker who quotes the
single market without watching Combos. It could persist because the legs are hidden in a hash on the chain.

Rival explanations: hedges are done within seconds, so nothing is left at the next open. Parlay buyers pick
favourites, so the feature only restates the price (a control). Or the demand is uninformed, and prices fall back.

## 3. Validation

**Data.** SII-WANGZJ/Polymarket_data, release 2026-12-24 (trades, markets) and tag v2026-12-24.1 (`combos`). Match
questions only ("A vs B", "win on <date>", "spread:", "O/U"), scheduled life 2 to 30 days. The date in the event's slug must lie 0
to 2 days before `end_date`, which is then the scheduled start of the match. Bars stop there, so nothing in-play is used.
Markets need 20 trades in their first 32 hours and 33 bars. **Combo activity is never used to select markets.** All
markets of one match, in any event, form one cluster. Matches with a market scored in an earlier test split are removed.

| Split | Created from | Scheduled end before |
|---|---|---|
| Dev: train + validation | 2026-07-01 | 2026-11-01 |
| Test, scored once | 2026-11-01 | 2026-12-23 |

Validation = the 30 % of dev markets that start last (`chronological_split`). Dev markets overlapping it are dropped.

**Gate**, on all decision bars whose next bar trades. Entry is the open of bar t+1.
- Primary target: the close 24 bars after t, or the last close before the match if that comes first, minus entry. The
  payoff is left out on purpose: it adds the noise of the match itself, and an agent can sell before the start.
- Secondary: 1 and 8 bars, the payoff, and only fill bars that trade at least 100 dollars.
- Slope on the feature. Controls: price, p(1-p), log-odds change over 1, 8 and 32 bars, life left, taker imbalance (24 bars).
- Net return of buying YES when a linear forecast fitted on train exceeds the round trip of 1.2 cents, with and without the feature.
- Share of the feature that the controls explain. All intervals are 95 % and resample matches.
- Smallest slope worth having: 0.024, or 1.2 cents at a feature value of 0.5. The report says whether the interval could show it.

**A/B.** `scripts/train.py`, seeds 0 to 4, 120,000 steps, 4 envs, `--n-steps 1024 --initial-cash 1 --half-spread 0.005
--no-idle-fills`, final model. At most 1,500 dev and 800 test markets, 3 per match. The arms differ only by `--extra-features combo_demand`.

**Test metrics.** Gate slope on the test sample, mean return per market, Sharpe across markets, annualised Sharpe of the
daily portfolio, spread across seeds. One planned repeat refuses fills in bars under 100 dollars.

## 4. Rejection rule (fixed before any trade was downloaded)

Reject for the default observation set if **any** holds:
1. On validation, the primary slope does not have an interval above 0, **or** the forecast rule with the feature does not
   have a net return with an interval above 0, **or** the controls explain over 90 % of the feature.
2. The test gap in mean return (candidate minus baseline, seeds averaged) has an interval that includes 0 or lies
   below it, at the main settings or in the 100-dollar repeat.
3. The candidate wins in fewer than 4 of 5 seeds. A win needs a higher Sharpe across markets **and** trades in at
   least 20 % of test markets.

If fewer than 3 of 5 baseline seeds trade in at least 20 % of test markets, the A/B is also reported as uninformative.
Training still runs because the task requires it.

## 5. Amendment, after the first validation gate and before any training or test scoring

The data rule in section 3 was wrong for esports, UFC and tennis. There `end_date` is after the match, so the first gate's "pre-match"
returns included play. League codes in which over half of the dev markets were within 5 cents of 0 or 1 at `end_date` are now
excluded from both splits, and the gate is rerun. The test split was not read for this. Feature, targets, controls, seeds and
rejection rules are unchanged. The first gate had already failed rule 1 (slope -0.032 [-0.104, 0.032]) and is kept in
`results_20270102/gate_first_sample.json`. The verdict needs the rerun, and the report shows both.
