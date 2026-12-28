# Evaluation: 2026-12-28, `sibling_catchup`

**Reviewer verdict: DO NOT MERGE the feature into the default observation set.** Two of the
three rejection rules fixed in the plan were triggered. The third passed only because four
of five candidate policies never trade. No leak or bug that invalidates the metrics was found.

Three results matter beyond this feature:

1. **Stale outcomes do not catch up.** After the siblings moved by 8.3 cents on average, this
   market's price followed by 0.2 cents within 24 hours. The siblings moved back by 2 to 3.
2. **The dataset stores wrong payoffs for April to July 2026.** For most `neg_risk` markets
   that ended then, it holds the last quote (`0.0005/0.9995`) and not 0/1. Samplers that
   ask for exactly 0/1 drop them silently. This also affects the test samples of the
   2026-12-24 and 2026-12-26 runs (section 3, finding 4).
3. **The A/B is uninformative again.** 1 of 5 baselines and 0 of 5 candidates trade in at least
   20 % of test markets.

## 1. Context and overview

In a `neg_risk` event exactly one listed outcome pays 1. If the other outcomes have moved
since this market last traded, its price should be stale:

```
L_t    = time of this market's last trade before the end of bar t
q_j(x) = price of sibling j's last trade strictly before time x
out_t  = clip(-sum_j [q_j(end of bar t) - q_j(L_t)], -0.5, 0.5)
```

Positive means the siblings fell, so this YES should rise. 0 means no news, or a change that
cannot be known. There is nothing to tune, and nothing was changed after seeing results. The
idea came from yesterday's `event_sum_gap` report. Enable it with
`--extra-features sibling_catchup`.

**Also on this branch**, used by both arms:
- The leak fix, opt-in fill settings, `event_sum_gap` and its scripts from earlier unmerged
  runs, cherry-picked unchanged. The leak fix **changes defaults**, so review it separately.
- A bar column `event_move`. It is NaN without event information, and the feature then
  raises an error instead of returning zeros.
- A sampler fix that snaps closed markets within 1 cent of a payoff to it. Among events
  snapped this way, 99.5 to 99.9 % have exactly one YES in each month from April to July, like
  the untouched ones. The plan was amended for this before any feature result was read.

## 2. Metrics

### 2.1 Setup

| Split | Period | Traded markets, one per event |
|---|---|---|
| Train | created from 2026-03-01, ended before validation starts (2026-05-21) | 507 |
| Validation | the 20 % of dev markets that start last, scheduled to end by 2026-06-30 | 140 |
| Test (scored once, plus the planned 100-dollar repeat) | created from 2026-07-01, ended by 2026-09-30 | 537 |

- **Data:** real Polymarket trades, release 2026-12-24, `neg_risk` events with 3 to 30
  outcomes. Dev and test share no event. 51 dev markets that overlapped validation were dropped.
- **Training:** SB3 PPO (PyTorch, not RLlib) through `scripts/train.py`, 122,880 steps,
  5 seeds per arm, final model scored.
- **Costs:** 0.5 cents plus 10 bps on each fill in training and scoring, none at settlement,
  no fill in idle bars. 0.5 cents is also the median half-spread measured on dev.
- **Earlier experiments on the same data:** none on these test events. Three scored other
  markets from overlapping months.

All 308 tests pass, 12 of them written for this run. They found no look-ahead, which is evidence and
not proof. The perturbation tests change bars, and the raw trades of this market, its siblings
or both. They catch four planted leaks. An environment test confirms that the feature at t is
paired with a fill at the open of t+1. The project configures no linter. New files pass
default `ruff`, and older warnings remain elsewhere. None of the three debugging attempts was
needed. A crash in the data sampler was fixed before validation.

### 2.2 Validation gate: rule 1 triggered

Slopes on the feature, in means, with price, momentum, life left and `event_sum_gap` as
controls. Only bars whose next bar trades are used. Intervals are 95 % and resample events.

| Move explained | Train | Validation |
|---|---|---|
| Close of bar t to next open (cannot be traded) | -0.046 [-0.094, 0.001] | -0.014 [-0.068, 0.033] |
| **Next open to 24 bars later (rule 1)** | -0.006 [-0.050, 0.041] | **-0.006 [-0.136, 0.123]** |
| Same, fill bar trades at least 100 dollars | +0.072 [-0.119, 0.267] | -0.048 [-0.557, 0.636] |
| Share of simulated fair markets that would pass | 2.5 % | 5.0 % |

A full catch-up would give slopes that add up to about 1. The plan's rival explanation was that
the next trade already prints at the new level. That is also wrong: the first row is not positive.

| Buying YES when a linear forecast exceeds 1.2 cents, validation | Net return |
|---|---|
| Controls | +2.7 cents [-7.3, 14.0] |
| **Controls and feature (rule 1)** | **+2.1 cents [-7.3, 13.0]** |

The rule rests on about 275 bars in 44 markets, so it says little either way.

### 2.3 Test split: rule 2 triggered, rule 3 passed

One unit of cash per market, one deterministic episode each.

| Run (seeds 0 / 1 / 2 / 3 / 4) | Mean return, % | Sharpe (markets) | Sharpe (daily, annualised) | Markets traded, % |
|---|---|---|---|---|
| Baseline | -0.1 / -0.7 / 0 / -0.1 / -1.4 | -0.01 / -0.05 / 0 / -0.01 / -0.04 | -0.3 / -2.3 / 0 / -0.6 / -2.2 | 4 / 9 / 0 / 3 / 24 |
| Candidate | 0 / 0 / -1.4 / 0 / 0 | 0 / 0 / -0.06 / 0 / 0 | 0 / 0 / -2.8 / 0 / 0 | 0 / 0 / 10 / 0 / 0 |
| Buy and hold | 3.9 [-34, 61] | 0.01 | 0.4 | 100 |
| Random | -34 to -17 | -0.37 to -0.08 | -13.4 to -0.6 | 90 to 91 |

| Candidate minus baseline | Test | Test, no fill under 100 dollars | Validation |
|---|---|---|---|
| Mean return, percentage points (rule 2) | **+0.2 [-0.6, 1.0]** | **-0.3 [-0.9, 0.3]** | -0.6 [-2.5, 1.1] |
| Sharpe (markets) | +0.01 [-0.03, 0.05] | -0.02 [-0.05, 0.02] | -0.02 [-0.10, 0.03] |
| Sharpe (daily) | +0.5 [-0.9, 1.6] | -0.7 [-1.8, 0.8] | -0.7 [-2.7, 0.8] |
| Seeds with higher Sharpe (rule 3) | **4 of 5, needed 4** | 1 of 5 | 2 of 5 |

- **Rule 3 is not a success.** In all four winning seeds the candidate made no trade, and a
  Sharpe of 0 beats a small loss. The only candidate that trades loses more than its baseline.
- By seed the test gap is +0.1 / +0.7 / -1.4 / +0.1 / +1.4 percentage points, standard error 0.5.

## 3. Case against merging

**Start from the loss.** Two favourites in a thin event print 15 cents lower, the feature
jumps, and the agent goes all-in on this YES. But the prints were small sales that hit the bid.
The siblings recover, nobody trades this market, and the agent holds an outsider that settles
at 0 with no exit. This needs only a thin event. After a value above 5 cents, just 22 % of next
bars traded on dev and 10 % on test, and the median one traded 6 dollars. A fall over 20 cents
within 24 hours followed 5.7 % of those bars on dev and 6.5 % on test. Rises of that size
followed 4.4 % and 3.6 %.

Findings from reviewing the diff, by severity:

1. **High: the assumed effect is absent**, before any cost (section 2.2). Large values were
   followed by average 24-hour returns of -0.75 cents on dev and -0.80 on test.
2. **High: the A/B cannot isolate the feature.** Most policies hardly trade.
3. **High: no capacity.** 84 to 90 % of the fill bars after a large value trade under 100
   dollars, and idle markets are exactly where the feature is active.
4. **High, inherited: biased test samples in two earlier runs.** The 2026-12-24 and 2026-12-26
   test periods cover April to July 2026 with an exact 0/1 filter. For markets outside
   `neg_risk`, the filter keeps only 48 to 73 % of closed ones in those months. Neither run was
   repeated here. Both rejected their feature.
5. **Medium, last prints are not quotes:** a sibling print on the bid or the ask counts as
   a move. This probably explains part of the reversal, but it was not measured separately.
6. **Medium, survival:** 726 of 1,424 active dev candidates and 1,328 of 1,865 on test were
   dropped for having under 33 bars. Both arms share this.
7. **Medium, sampling uses the final snapshot** for the number of outcomes and scheduled ends.
8. **Medium, non-stationarity:** values above 5 cents rise from 7.0 % of bars on dev to
   9.9 % on test, while the share of next bars that trade falls from 32 % to 17 %.
9. **Low, unknown looks like "no news":** a sibling without an earlier trade adds 0.
   The feature is exactly 0 in 36 % of dev bars.
10. **Low, dimensionality and collinearity:** it adds 32 inputs, and training ran at 237 to
    301 steps/s against 579 to 704. The controls explain 11 % of it on dev. The highest rank
    correlation is 0.29, with `event_sum_gap`.
11. **Low, post hoc:** the "who moves next" measurement was added after the test was scored, to
    explain the result. It uses last prints, so it is not a return anyone could earn.

**Deviations from the plan:** the sampler amendment above, and 698 dev and 537 test events
instead of up to 900 and 600, because fewer passed the filters.

## 4. Next steps

1. **Stop testing sibling prices as a buy signal at hourly bars.** The level (yesterday) and
   the change (today) both showed no usable effect. Do not add a decay or a threshold.
2. **Keep the payoff fix, and port it to `build_sample.py`** before sampling April to July 2026
   again. Then decide whether to repeat the 2026-12-24 and 2026-12-26 test scores.
3. **Fix the rule that rewards idle policies:** count a seed as a win only if the candidate
   trades in at least 20 % of markets.
4. **Pause RL feature A/Bs until a baseline trades.** This is the third run in a
   row that was uninformative for this reason. The gate took 14 seconds and gave the same verdict.
5. **Use a new test period.** These 537 events are now used.
6. **Owner decisions still open:** merge the leak fix, and choose the default fill settings.

## Reproduce

```
export PYTHONPATH=.
R=docs/daily_plans/results_20261228
# One split at a time: two parallel downloads hit the host's rate limit.
for s in dev28 test28; do python scripts/build_event_sample_20261227.py --split $s --out data/$s; done
python scripts/catchup_gate_20261228.py --out $R/gate.json
scripts/run_ab_20261228.sh
python scripts/catchup_eval_20261228.py --split val --out $R/val.json
python scripts/catchup_eval_20261228.py --split test --out $R/test.json
python scripts/catchup_eval_20261228.py --split test --min-fill-usd 100 --out $R/test_100usd.json
python scripts/catchup_risk_20261228.py --out $R/risk.json
```

Raw results: `docs/daily_plans/results_20261228/`. Plan: `docs/daily_plans/plan_20261228.md`.
