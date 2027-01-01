# Evaluation: 2027-01-01, `series_bias`

**Reviewer verdict: DO NOT MERGE the feature into the default observation set.** All three
rejection rules fixed in the plan were triggered. No leak or bug that invalidates the final metrics
was found. One sampler bug was found and fixed before training finished (section 2.5).

Three results matter beyond this feature:

1. **Past mispricing of a question series does not repeat.** The predicted slope was +1. The
   measured one is negative on train, validation and test.
2. **For coin price questions, the "bias" looks like the past price trend.** When Bitcoin has
   risen, all past "Bitcoin above X" markets look too cheap together. The trend itself was not measured.
3. **The A/B is uninformative again.** 1 of 5 baselines trades in 20 % of test markets.

## 1. Context and overview

Many questions come back with a new date: "Bitcoin above X on <date>", "Elon Musk # tweets". The
feature asks whether YES was too cheap or too expensive in the earlier events of the same series:

```
J     = markets of the series in other events that were scheduled to end in the 90 days before this market was
        created, had at least 20 trades in their first 32 h, and looked decided (last price within 5 cents of 0 or 1)
p_j   = price of j after its first 32 h          v_j = last price of j before this market was created
B     = sum(v_j - p_j) / (sum(p_j * (1 - p_j)) + 25)
out_t = B * close_t * (1 - close_t)
```

B is roughly the log-odds shift that would have corrected the past prices, and `out_t` turns it into
a price change. Positive means YES used to be too cheap. 0 means no evidence. The hypothesis was
that the same crowd makes the same mistake again: a **positive** relation with later returns, with
slope +1. It is the first feature to use earlier, finished markets. Enable it with
`--extra-features series_bias`. No parameter was changed after seeing results.

**Also on this branch**, used by both arms:
- The leak fix and opt-in fill settings of earlier runs, cherry-picked unchanged. The leak fix
  **changes defaults**, so review it separately.
- `polymarket_gym/series_bias.py`, and a `listing_bias` value per market that reaches the features as a bar
  column. It is NaN if the sample has no series data, and the feature then raises an error.
- An optional `history_bars` attribute that shortens the history a feature receives.

## 2. Metrics

### 2.1 Setup

| Split | Period | Gate pool: markets (events) | A/B sample |
|---|---|---|---|
| Train | created from 2026-05-01, ended before validation starts | 3,415 (1,055) | 939 |
| Validation | gate: created from 2026-08-01. A/B: the 30 % that start last | 1,949 (696) | 450 |
| Test (scored once, plus the planned 100-dollar repeat) | created from 2026-10-01, scheduled to end before 2026-12-22 | 866 (465) | 709 |

- **Data:** real Polymarket trades, release 2026-12-24, 1h bars. Only series with at least 3 earlier
  events, without weather, "up or down" and match questions. Dev and test share no event.
- **Training:** SB3 PPO (PyTorch, not RLlib) through `scripts/train.py`, 122,880 steps, 5 seeds per
  arm, final model scored.
- **Costs:** 0.5 cents plus 10 bps on each fill in training and scoring, none at settlement, no
  fill in idle bars. Order size and market impact are ignored.
- **Earlier experiments on the same data:** none on these test events. Eight earlier real-data runs scored
  other markets, several of them from the same test and dev months.

All 299 tests pass, 15 of them for this feature. They found no look-ahead, which is evidence and not
proof. The perturbation tests change or remove later bars, and all trades after a market's creation.
They catch six planted leaks, three of them built from future returns. An environment test confirms that the
feature at t is paired with a fill at the open of t+1. The formula matches a separate market-by-market
calculation. The project configures no linter. New files pass default `ruff`, and the 10 warnings in the
edited files are also on `main`.

### 2.2 Validation gate: rule 1 triggered

One row per market. Entry is the first traded open after 32 bars, and the return runs to the payoff. Controls are
price, p(1-p), log-odds change since listing, life left and taker imbalance. Intervals are 95 %. The
second one resamples whole series, because errors within a series are related.

| Slope on the feature (hypothesis: +1) | By events | By series |
|---|---|---|
| Train | -3.44 [-4.96, -2.09] | [-5.16, 1.24] |
| **Validation (rule 1)** | **-1.04 [-2.70, 0.68]** | **[-2.15, 0.90]** |
| Validation, 24 bars instead of payoff | -0.63 [-1.44, 0.22] | [-1.35, 0.94] |
| Validation, fill bar trades at least 100 dollars (304 markets) | -0.57 [-3.13, 3.00] | [-2.60, 6.05] |
| Test (planned, scored once) | -1.80 [-3.57, -0.20] | [-3.90, -0.00] |

| Buying YES when a linear forecast exceeds 1.2 cents, net | Validation | Test |
|---|---|---|
| Controls | +1.9 cents [-1.5, 5.4] | +1.1 [-3.4, 6.2] |
| **Controls and feature (rule 1)** | **+0.1 cents [-3.9, 4.1]** | +1.8 [-2.3, 5.7] |

- **Power:** the predicted +1 lies outside both validation intervals, so this is more than a lack of data. A
  much weaker positive effect is not excluded.
- **The gate itself is sound:** simulated fair payoffs pass it in 1 to 4 % of draws.
- **Not redundant:** the controls explain 2 % of the feature on validation, far below the 90 % limit.

### 2.3 Why it fails

| Post hoc, slope to the payoff (by events) | Dev | Test |
|---|---|---|
| Coin price questions | -3.03 [-4.21, -1.83] | -1.43 [-3.41, 0.49] |
| Other questions | -0.35 [-2.09, 1.38] | -2.36 [-4.70, 1.46] |

For "Bitcoin above X", the average B was +0.11 for markets created in May, -0.27 in August and +0.48 in October. A habit
of the crowd would not swing like that, but a coin's price trend could. The plan named this rival explanation.
The dev slope comes mostly from coins, where a high B was followed by losses.

**Do not read the negative slope as a discovered reversal strategy.** The sign was not predicted, on dev it rests
on coin questions, most intervals by series include 0, and no forecast rule earned a significant return after costs.

### 2.4 Test split: rules 2 and 3 triggered

One unit of cash per market, one deterministic episode each.

| Run (seeds 0 / 1 / 2 / 3 / 4) | Mean return, % | Sharpe (markets) | Sharpe (daily, annualised) | Markets traded, % |
|---|---|---|---|---|
| Baseline | 0.4 / 0 / 0 / 0 / -0.9 | 0.02 / 0 / 0 / 0 / -0.03 | 1.1 / 0 / 0 / 0 / -1.4 | 18 / 0 / 0 / 0 / 24 |
| Candidate | 0 / 0 / 0 / 0.6 / -0.2 | 0 / 0 / 0 / 0.01 / -0.02 | 0 / 0 / 0 / 0.6 / -0.9 | 0 / 0 / 0 / 40 / 5 |
| Buy and hold | -19.4 [-30.7, -6.8] | -0.11 | -3.8 | 100 |
| Random | -38 to -23 | -0.41 to -0.08 | -12.7 to -3.6 | 89 to 91 |

| Candidate minus baseline | Test | Test, no fill under 100 dollars | Validation |
|---|---|---|---|
| Mean return, percentage points (rule 2) | **+0.2 [-0.5, 0.8]** | **+0.5 [0.0, 0.9]** | +0.7 [-0.7, 2.5] |
| Same, without the 5 largest gaps | +0.2 | +0.3 | -0.6 |
| Sharpe (markets) | +0.00 [-0.02, 0.03] | +0.03 [0.01, 0.05] | +0.03 [-0.01, 0.06] |
| Sharpe (daily) | +0.0 [-1.0, 1.1] | +1.0 [0.1, 1.7] | +1.5 [-0.4, 2.5] |
| Seeds won: higher Sharpe **and** trades in 20 % of markets (rule 3) | **1 of 5, needed 4** | 1 of 5 | 0 of 5 |

- By seed the test gap is -0.4 / 0 / 0 / +0.6 / +0.7 percentage points, with a standard error of 0.2.
- **Do not quote the 100-dollar column as a success.** Its intervals resample events, not seeds. By seed the gap is
  +0.2 / 0 / 0 / +1.1 / +1.0 points with a standard error of 0.24, so it is under 2 standard errors. Half of it comes from
  one active candidate, and much of the rest from a candidate that trades in 1 % of markets while its baseline loses. No baseline
  trades in 20 % of markets there. Rule 2 needed both columns above 0.
- 6 of the 10 policies never trade on test. Candidate seed 3 is the only active candidate, and its own return
  is not distinguishable from 0: +0.6 % [-2.2, 3.4].
- 1 of 5 baselines trades in at least 20 % of test markets. The plan's minimum was 3, so the A/B says
  little about the feature. The gate carries the evidence.

### 2.5 Debugging: 1 of 3 attempts used

The first training runs stopped with `market '2334279' has 30 bars, need >= 33`. The sampler counted trades
made after a scheduled end that falls on the hour. This also put such rows into the first gate run. After the fix
the entry rows equal the environment's own bars in all 2,209 A/B markets, and the gate was rerun before any
policy was scored. Its verdict did not change (slope -1.04 both times). Log: `debug_log.md`.

## 3. Case against merging

**Start from the loss.** Bitcoin rallies for weeks, so every past "Bitcoin above X" looks too cheap and the
feature reads high. The agent buys several strikes of the next event. Bitcoin turns, and all of them settle
at 0 on the same day. This needs only a trend that ends. It happened in the data: YES bought
at feature values above 0.01 lost everything in 62 % of markets on dev and 58 % on test, for a mean result
of -7.3 cents [-11.6, -2.8] and -9.1 [-18.2, 0.5] before costs. A single series supplies 40 % and 33 % of those markets.

Findings from reviewing the diff, by severity:

1. **High: wrong sign.** An agent that trusted the stated meaning of the feature would have lost money.
2. **High: it mixes habit with trend.** The formula cannot separate mispricing from a move of the underlying,
   and markets of one event or one week share that move.
3. **High: the A/B cannot isolate the feature**, because most policies do not trade.
4. **Medium, non-stationarity:** the 95 % quantile of B rises from 0.16 on dev to 0.36 on test, and the
   feature's standard deviation from 0.013 to 0.018.
5. **Medium, intervals may still be too narrow:** different series can share a driver, such as all coin
   ladders. Resampling series does not cover that.
6. **Medium, hindsight in the sample:** titles, scheduled ends and event groups come from the final snapshot, and only
   markets that closed within 1 cent of a clean payoff are kept (2 of 868 dropped on test). Both arms share this.
7. **Medium, earlier markets that stopped trading before looking decided are ignored.** This may bias B, and was not measured.
8. **Medium, capacity:** 82 % of entry bars after values above 0.01 trade under 100 dollars on dev, and 80 % on test.
9. **Low, crude matching:** the series key only removes dates and numbers. Reworded titles lose their history, and
   questions with the same title template but different rules are merged.
10. **Low, collinearity:** the largest rank correlation with a control is -0.25 on dev and -0.18 on test, with p(1-p).
11. **Low, dimensionality and cost:** 32 more inputs that differ only through the close, because B is fixed per
    market. Training ran at 312 to 325 steps/s against 844 to 921.

**Deviations from the plan:** none in the rules. Section 2.3 and the tail counts are post hoc.

## 4. Next steps

1. **Drop this idea. Do not flip the sign on this data.** If the reversal is worth testing, fix its sign and rules
   first and use markets created after this release, excluding coin questions or controlling for the coin's trend.
2. **Keep the one-row-per-market gate.** It took 2 seconds, used 4 times more validation markets than
   the A/B, and gave the same verdict.
3. **Resample whole series as well as events.** On train the two disagree: only the event interval excludes 0.
4. **Stop running this A/B until a baseline trades.** This is unchanged from earlier runs and
   needs the owner's agreement, because the task requires training.
5. **Use new test markets.** These 866 are now used. Only a newer data release will supply many more in recurring series.
6. **Give the job a Hugging Face account token.** Anonymous downloads were rate limited several times in this run.
7. **Owner decisions still open:** merge the leak fix, and choose the default fill settings.

## Reproduce

```
export PYTHONPATH=.
R=docs/daily_plans/results_20270101
python scripts/build_series_sample_20270101.py --report $R/sample.json   # writes data/dev0101, data/test0101
python scripts/series_gate_20270101.py --out $R/gate.json
scripts/run_ab_20270101.sh
python scripts/series_eval_20270101.py --split val --out $R/val.json
python scripts/series_gate_20270101.py --split test --out $R/gate_test.json
python scripts/series_eval_20270101.py --split test --out $R/test.json
python scripts/series_eval_20270101.py --split test --min-fill-usd 100 --out $R/test_100usd.json
python scripts/series_risk_20270101.py --out $R/risk.json
```

Raw results: `docs/daily_plans/results_20270101/`. Plan: `docs/daily_plans/plan_current.md`.
