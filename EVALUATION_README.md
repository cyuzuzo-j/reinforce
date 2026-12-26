# Evaluation: 2026-12-26, `deadline_decay`

**Reviewer verdict: DO NOT MERGE the feature into the default observation set.** Two of the
three rejection rules fixed in the plan were triggered. The third passed, but only because
the rule was badly designed. No leak was found.

Three results matter beyond this feature:

1. **The rank IC gate gives false positives.** The feature passed it clearly (partial IC
   -0.133). On simulated prices that are fair by construction it passes even more
   clearly (about -0.55). Measured on means, there is no edge (section 2.2).
2. **No linear edge after costs** was found in the existing inputs, with or without the feature.
3. **The A/B is uninformative.** Only 2 of 5 baselines trade in at least 20 % of test
   markets, and no candidate does.

## 1. Context and overview

For markets that ask "will X happen by date D?", the feature is the price fall due over the
next 24 hours if nothing happens:

```
h_t   = hours from the close of bar t to the deadline
s_t   = max(h_t - 24, 0) / h_t
out_t = (1 - p_t)^s_t - (1 - p_t)          p_t = close of bar t
```

It assumes X arrives at a constant rate. In a fair market, jumps to 1 pay exactly for this
fall. The hypothesis was that YES buyers overpay, so that high values precede losses. It is the
first feature to use hours left. Enable it with `--extra-features deadline_decay`. Nothing
was changed after seeing results.

**Also on this branch**, used by both arms:
- The leak fix and opt-in fill settings of earlier runs, cherry-picked. The leak fix
  **changes defaults**, so review it separately.
- A `hours_to_end` input column for features. It is NaN without a schedule, and the feature
  then raises an error instead of returning zeros.
- An optional `history_bars` attribute that shortens the history a feature receives.

## 2. Metrics

### 2.1 Setup

| Split | Period | Markets |
|---|---|---|
| Train | created from 2024-12-01, ended before validation starts (2026-01-22) | 861 |
| Validation | the 20 % of dev markets that start last, deadline by 2026-03-31 | 253 (135 events) |
| Test (scored once, plus the planned 1-cent repeat) | created from 2026-04-08, deadline by 2026-12-22 | 612 (387 events) |

- **Data:** real Polymarket trades, release 2026-12-24, only "by/before date" questions
  with 7 to 45 days to run. 149 dev markets that overlapped validation in time were dropped.
- **Training:** SB3 PPO (PyTorch, not RLlib) through `scripts/train.py`, 122,880 steps,
  5 seeds per arm, final model scored.
- **Costs:** 0.5 cents plus 10 bps on each fill in training and scoring, none at settlement,
  no fill in idle bars. Order size and market impact are ignored.
- **Earlier experiments on the same data:** none on these test markets, but two scored other
  markets from the same months. Four used parts of the dev period.

All 304 tests pass. They found no look-ahead, which is evidence and not proof. The
perturbation test runs on bars and on raw trades, and catches four planted leaks. An
environment test confirms that the feature at t is paired with a fill at the open of t+1. The
project configures no linter. New files pass default `ruff`, and older warnings remain
elsewhere. None of the three debugging attempts was needed.

### 2.2 Validation gate: rule 1 passed, but the rule is flawed

Returns run from the next open to 24 bars later, with the payoff used once a market has ended.
Intervals are 95 % and resample events. "Mid" removes the bid-ask bounce.

| Test | Train | Validation |
|---|---|---|
| Partial rank IC, raw (rule 1) | -0.140 [-0.155, -0.127] | **-0.133 [-0.170, -0.095]** |
| Partial rank IC, mid (rule 1) | -0.119 [-0.133, -0.106] | **-0.122 [-0.159, -0.085]** |
| Same, on simulated fair prices, 5 draws | -0.61 to -0.64 | **-0.54 to -0.57** |
| Slope in means, raw | +0.041 [-0.055, 0.109] | **+0.034 [-0.110, 0.155]** |
| Mean return when the feature exceeds 2 cents | -0.5 cents [-1.3, 0.3] | +0.6 cents [-1.7, 2.8] |

A fair price on these markets falls a little on most days and sometimes jumps to 1. Ranks
see the many small falls and ignore the size of the jumps, so the IC is negative without any
edge. The slope and the simulation were added **after** the gate passed. They weaken the
result, so they were not a search for a better one.

**Edge check from the plan** (validation, forecast above 1.2 cents, net of costs):

| Linear model | YES only | YES or NO | R² |
|---|---|---|---|
| Controls | +0.7 cents [-0.8, 2.8] | +0.3 [-2.6, 2.8] | 0.0000 |
| Controls and feature | -0.2 cents [-4.3, 3.5] | +0.6 [-2.1, 3.1] | 0.0004 |

### 2.3 Test split: rules 2 and 3 triggered

One unit of cash per market, one deterministic episode each.

| Run (seeds 0 / 1 / 2 / 3 / 4) | Mean return, % | Sharpe (markets) | Sharpe (daily, annualised) | Markets traded, % |
|---|---|---|---|---|
| Baseline | -2.1 / 0 / -9.1 / 0.3 / 0 | -0.01 / 0 / -0.07 / 0.03 / 0 | -0.2 / 0 / -1.8 / 0.8 / 0 | 97 / 0 / 96 / 6 / 0 |
| Candidate | 0 / 0 / -0.8 / 0.0 / 0.0 | 0 / 0 / -0.04 / -0.04 / 0.03 | 0 / 0 / -1.2 / -2.0 / 1.3 | 0 / 0 / 6 / 0.3 / 0.5 |
| Buy and hold | -15.7 | -0.08 | -1.0 | 100 |
| Random | -51 to +17 | -0.56 to 0.01 | -7.8 to 0.4 | 98 to 99 |

| Candidate minus baseline | Test | Test at 1 cent | Validation |
|---|---|---|---|
| Mean return, pp (rule 2) | **+2.0 [-3.1, 6.8]** | +3.7 [-1.3, 8.4] | -3.8 [-13.7, 5.4] |
| Sharpe (markets) | 0.00 [-0.04, 0.04] | 0.00 [-0.05, 0.04] | -0.05 [-0.11, 0.02] |
| Sharpe (daily) | -0.16 [-1.03, 0.49] | -0.34 [-1.18, 0.43] | -0.93 [-2.63, 0.70] |
| Seeds with higher Sharpe (rule 3) | **3 of 5, needed 4** | 3 of 5 | 1 of 5 |

- **The +2 pp is not skill.** The candidates stay in cash while two baselines nearly buy and
  hold, and holding YES lost money on test. On validation those two baselines gained, and
  the gap has the opposite sign.
- By seed the test gap is +2.1 / 0 / +8.3 / -0.3 / 0.0 pp, with a standard error of 1.6 pp.
- One random seed made +17 % from outliers. Averages on this split are fragile.

## 3. Case against merging

**Start from the loss.** Suppose a bigger account learns the hypothesis from the rank IC and
sells what is "due to decay", for example by buying NO. It earns a cent or two on most days.
Then a ceasefire is signed, YES jumps to 1, and all correlated "by date" markets jump with
it. On dev, when more than 5 cents were due, 12.0 % of 24-hour returns were rises above 20
cents and 9.9 % were falls of that size. Today's env can only buy YES, so the loss there is the
reverse: holding a YES price that decays to 0. On test those falls were more common, 12.7 %
against 9.9 % rises.

Findings from reviewing the diff, by severity:

1. **High: no edge in means** (section 2.2).
2. **High: rule 1 cannot reject this feature.** It passes on fair prices. A reader who sees
   only the IC table would wrongly conclude that there is a strong signal.
3. **High: the A/B cannot isolate the feature.** Active and idle seeds decide the gap.
4. **High: no upside by design.** The env can only buy YES, so even a correct hypothesis
   only teaches the agent to stay in cash.
5. **Medium, non-stationarity:** the mean return above 5 cents changes sign, from +1.2 cents
   on dev to -0.8 on test (both intervals include 0). The feature's mean rises
   from 0.0115 to 0.0154.
6. **Medium, collinearity:** rank correlation on train is 0.82 with price and 0.83 with
   p(1-p). A linear fit on all controls explains only 15 % of its variance on dev, because the
   rest sits in a few large values near the deadline.
7. **Medium, limited scope:** it was only tested on deadline questions. On a match or an
   election the constant-rate assumption is wrong, and the default set covers those too.
8. **Medium, parsed deadlines:** a regular expression reads the date and guesses a missing
   year. Exact wording, such as time zones or "announced by", is not checked.
9. **Medium, survival:** only markets resolved by the 2026-12-24 snapshot are included.
10. **Low, simulation:** the fair-price check draws once per market and day. It shows the
    size of the artefact, not an exact null distribution.
11. **Low, cost:** training ran at about 190 steps/s against 765 to 1,156. The time goes to
    pandas calls on every step, so `history_bars` helps little here.

**Corrections and deviations:**
- The plan says `end_date` would leak because it is the day of the event for some YES
  markets. The sample does **not** support a systematic leak. `end_date` is over 2 days early
  for 5.7 % of YES and 4.8 % of NO markets on dev, and under 1 % on test. Using the question is still
  safer, but earlier results are not called into question by this.
- `tests/test_no_lookahead.py` got the new column in its input data. No check was relaxed.

## 4. Next steps

1. **Replace the rank IC gate** with a test on mean returns after costs, and require
   that it does not pass on simulated fair prices. `decay_null_20261226.py` can be adapted.
2. **Do not train on a feature until a simple model beats costs on validation.** This is
   the fourth run in which idle or losing policies hid the answer.
3. **Consider letting the env buy NO.** Without it, any feature that says "YES is too
   expensive" is worth nothing. This is a design decision for the owner.
4. **Do not retune the 24 hours.** The slope is flat, so there is nothing to tune towards.
5. **Use new test markets.** These 612 are now used.
6. **Owner decisions still open:** merge the leak fix, and choose the default fill settings.

## Reproduce

```
export PYTHONPATH=.
for s in dev test; do python scripts/build_deadline_sample_20261226.py --split $s --out data/$s; done
R=docs/daily_plans/results_20261226
scripts/run_ab_20261226.sh
python scripts/decay_ic_20261226.py --out $R/ic.json
python scripts/decay_null_20261226.py --out $R/null.json
python scripts/decay_eval_20261226.py --split test --out $R/test.json
python scripts/decay_eval_20261226.py --split test --half-spread 0.01 --out $R/test_1c.json
python scripts/decay_risk_20261226.py --out $R/risk.json
```

Raw results: `docs/daily_plans/results_20261226/`. Plan: `docs/daily_plans/plan_20261226.md`.
