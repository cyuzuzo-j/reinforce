# Evaluation: 2027-01-02, `combo_demand`

**Reviewer verdict: DO NOT MERGE the feature into the default observation set.** All three
rejection rules fixed in the plan were triggered. No leak or bug that invalidates the final metrics
was found. The first sample was wrong and was rebuilt before training (section 2.5).

Three results matter beyond this feature:

1. **Parlay demand does not predict prices before a match.** The validation slope is +0.0001
   [-0.013, 0.014]. This is a real null: the interval excludes the smallest useful slope, 0.024.
2. **`end_date` is not always the start of a match.** For esports, UFC and tennis it lies after the match, so
   a "pre-match" sample built on it contains play.
3. **The A/B just meets the plan's minimum this time.** 3 of 5 baselines trade in at least 20 % of test
   markets, as on 2026-12-25 and 2026-12-29 but not in the last three runs. All four that trade have a negative mean return.

## 1. Context and overview

A Combo is a parlay: it pays only if several outcomes in different markets all happen. The feature
asks whether recent parlays need YES or NO in this market:

```
Y_b, N_b = Combos first traded in bar b with a leg that needs YES / NO in this market
out_t    = sum(Y - N, bars t-23 .. t) / (sum(Y + N, bars t-23 .. t) + 10)
```

It runs from -1 to 1. Positive means parlay buyers need YES. 0 means no evidence. The hypothesis was
that sellers of parlays hedge by buying the legs, and that single bets follow the same opinions: a **positive**
relation with later returns. It is the first feature to use the `combos` table, published in tag
`v2026-12-24.1`. Enable it with `--extra-features combo_demand`. No parameter was changed after seeing results.

**Also on this branch:**
- Used by both arms: the leak fix and opt-in fill settings of earlier runs, cherry-picked unchanged. The leak fix
  **changes defaults**, so review it separately.
- `polymarket_gym/combo_flow.py` and two bar columns, `combo_yes` and `combo_no`, read from an optional
  `combo_legs.parquet`. Without that file they are NaN, and the feature raises an error.
- An optional `history_bars` attribute that shortens the history a feature receives.

## 2. Metrics

### 2.1 Setup

| Split | Period | Markets (matches) |
|---|---|---|
| Train | created from 2026-07-01, ended before validation starts (2026-10-01) | 966 (762) |
| Validation | the 30 % of dev markets that start last, scheduled to end before 2026-11-01 | 450 (385) |
| Test (scored once, plus the planned 100-dollar repeat) | created from 2026-11-01, scheduled to end before 2026-12-23 | 800 (622) |

- **Data:** real Polymarket trades, release 2026-12-24, 1h bars, match questions only. Combo activity was never used to
  choose markets. 84 dev markets that overlapped validation were dropped. Dev and test share no match.
- **Training:** SB3 PPO (PyTorch, not RLlib) through `scripts/train.py`, 122,880 steps, 5 seeds per arm, final model scored.
- **Costs:** 0.5 cents plus 10 bps on each fill in training and scoring, none at settlement, no fill in idle
  bars. 0.5 cents is also the median half-spread measured on train and validation. Order size and market impact are ignored.
- **Earlier experiments on the same data:** none on these test matches. Eleven earlier real-data runs scored other
  markets, seven of them with test periods that reach into the same months.

All 297 tests pass, 12 of them for this feature. They found no look-ahead, which is evidence and not proof. The
perturbation tests change or remove later bars and later raw Combos. They catch four planted leaks, two of them built from
the future return. An environment test confirms that the feature at t is paired with a fill at the open of t+1. The project
configures no linter. New files pass default `ruff`, and the 10 warnings left in the edited files are also on `main`.

### 2.2 Validation gate: rule 1 triggered

Returns run from the next open to the close 24 bars after t, or to the last close before the match if that
comes first. Controls are price, p(1-p), three past returns, life left and taker imbalance. Intervals are 95 % and resample matches.

| Slope on the feature | Train | Validation | Test (planned, scored once) |
|---|---|---|---|
| **24 bars (rule 1)** | -0.002 [-0.012, 0.007] | **+0.0001 [-0.013, 0.014]** | -0.014 [-0.034, 0.003] |
| 8 bars | 0.000 [-0.006, 0.006] | +0.000 [-0.007, 0.007] | -0.002 [-0.010, 0.005] |
| 1 bar | +0.001 [-0.001, 0.002] | -0.000 [-0.003, 0.002] | +0.001 [-0.001, 0.003] |
| 24 bars, fill bar trades at least 100 dollars | -0.000 [-0.010, 0.009] | +0.001 [-0.013, 0.014] | -0.016 [-0.043, 0.004] |
| 24 bars, at least 10 Combos in the window | +0.005 [-0.007, 0.015] | -0.003 [-0.023, 0.024] | -0.018 [-0.041, -0.003] |
| Payoff instead of price | +0.016 [-0.121, 0.147] | -0.110 [-0.323, 0.122] | -0.124 [-0.303, 0.067] |

- **Power:** the top of the validation interval is worth 0.7 cents at a feature value of 0.5. A round trip costs 1.2.
  The payoff row is too noisy to say anything.
- **Forecast rule:** buying YES when a linear forecast exceeds 1.2 cents chose only 6 validation bars, with a net result of
  -3.2 cents [-5.6, -1.4]. The rule needed an interval above 0.
- **Not redundant:** the controls explain 20 % of the feature on train, 34 % on validation and 40 % on test.
- **Do not read the one negative test interval as a reversal.** It is one of six rows, the sign was not predicted, and train and
  validation do not show it.

**Why it fails (post hoc, `risk.json`).** In bars with at least 3 new Combos, the price moved toward the demand by 0.10 cents
[0.02, 0.25] within the same hour on dev, and by -0.03 [-0.12, 0.05] in the next hour. On test the same-hour move is
-0.01 [-0.13, 0.10]. If hedging moves the price at all, it is tiny and over before the next open.

### 2.3 Test split: rules 2 and 3 triggered

One unit of cash per market, one deterministic episode each.

| Run (seeds 0 / 1 / 2 / 3 / 4) | Mean return, % | Sharpe (markets) | Sharpe (daily, annualised) | Markets traded, % |
|---|---|---|---|---|
| Baseline | 0 / -2.7 / -3.6 / -1.3 / -1.8 | 0 / -0.08 / -0.09 / -0.04 / -0.07 | 0 / -5.6 / -5.5 / -3.0 / -4.4 | 0 / 35 / 52 / 20 / 21 |
| Candidate | -2.6 / -0.7 / 0.4 / -3.3 / -1.0 | -0.05 / -0.03 / 0.03 / -0.05 / -0.03 | -2.9 / -2.1 / 1.9 / -2.8 / -2.7 | 49 / 37 / 8 / 54 / 14 |
| Buy and hold | -4.9 [-19.2, 14.6] | -0.02 | -1.5 | 100 |
| Random | -10.0 to -3.9 | -0.13 to -0.02 | -8.4 to -1.8 | 75 to 78 |

| Candidate minus baseline | Test | Test, no fill under 100 dollars | Validation |
|---|---|---|---|
| Mean return, percentage points (rule 2) | **+0.4 [-1.1, 2.1]** | **+0.1 [-1.1, 1.4]** | -0.1 [-2.0, 1.9] |
| Same, without the 5 largest gaps | -0.1 | -0.2 | +0.1 |
| Sharpe (markets) | +0.03 [-0.01, 0.07] | +0.02 [-0.01, 0.06] | -0.01 [-0.05, 0.04] |
| Sharpe (daily) | +2.0 [-0.6, 3.4] | +2.0 [-0.5, 3.3] | -0.6 [-3.0, 2.2] |
| Seeds won: higher Sharpe **and** trades in 20 % of markets (rule 3) | **1 of 5, needed 4** | 1 of 5 | 1 of 5 |

- **One touchdown bet makes nearly the whole gap.** In market 7293180, two candidates earned 769 % each. Without it the
  gap is +0.06 points. That market's `end_date` also looks like it was written after the event.
- By seed the test gap is -2.6 / +2.1 / +4.0 / -2.1 / +0.8 percentage points, with a standard error of 1.2. The intervals in the table
  resample matches, not seeds, so they understate the uncertainty.
- Candidate seeds 2 and 4 beat their baselines mostly by trading less (8 and 14 % of markets against 52 and 21 %).
- Exactly 3 of 5 baselines reach 20 % (seed 3 has 19.8 %), so the A/B is not "uninformative" by the plan's rule. In the
  100-dollar repeat only 2 do.

### 2.4 What was checked by hand

The feature formula, both bar columns and the window edge match separate calculations in the tests. The Combo table stores blocks, not times. The sampler uses
the time of the first known block at or after a Combo's first fill, so it can only be late. The delay is 0 blocks at the 99th percentile.

### 2.5 Debugging: 1 of 3 attempts used

The first gate showed 24-hour "pre-match" moves with a standard deviation of 18 to 23 cents. In esports markets, 94 to 100 % were already
decided at `end_date`. The sampler now drops leagues in which over half of the dev markets were decided by then, and the plan was amended before
training and before the test split was scored. The spread of returns fell to about 5 cents. **The first sample failed the gate too**
(-0.032 [-0.104, 0.032], `gate_first_sample.json`), so the repair did not change the verdict. Log: `debug_log.md`.

## 3. Case against merging

**Start from the loss.** It is Saturday, and thousands of parlays include the same favourites. The feature reads high on all of them, the
agent buys several at 60 to 90 cents and holds them into the matches. The favourites lose, and each stake goes to 0. This takes one afternoon of upsets.
The feature cannot warn of it, because it measures popularity. After values above 0.5, 40 % of test markets settled at 0 (44 % on dev), from a mean
entry of 63 cents (55 on dev). The mean result to the payoff was -2 cents [-15, 10] before costs.

Findings from reviewing the diff, by severity:

1. **High: no edge**, and here the data can exclude a useful linear one before the match.
2. **High: live availability is unproven.** On the chain a Combo shows only a hash of its legs. The table was assembled later by the publisher. Whether an
   agent could know the legs at the time of the fill was not checked. If it could not, the feature looks ahead in practice.
3. **Medium: `end_date` contains hindsight.** 7 test and 9 dev markets have end times that are not on a 5-minute mark, which suggests they were written after
   the event. Of the 7, 86 % were decided by then. The environment's clock uses this field **in both arms**. Without the 7, the test gap is +0.1 points.
4. **Medium: some play is left in the test sample.** The league rule was set on dev. On test, 27 markets are in leagues that would fail it. Without
   them the test slope is -0.011 [-0.032, 0.006] (`late_end.json`).
5. **Medium, non-stationarity:** the median number of Combos per window rises from 3 on dev to 8 on test, and the feature's standard deviation from 0.33 to 0.42.
   Combos moved to heavier trading in December, so older data says little about the future.
6. **Medium, collinearity:** parlay buyers pick favourites. The rank correlation with price is 0.40 on dev and 0.66 on test.
7. **Medium, capacity:** 39 % of fill bars after values above 0.5 trade under 100 dollars on dev, and 47 % on test.
8. **Medium, independence:** matches are treated as independent, but one parlay links several of them, so intervals may be too narrow.
9. **Low, equal weights:** a parlay counts once, whatever its size, and repeat fills are ignored. Sizes at the time of trading
   are not in the table. Using its lifetime volume would leak.
10. **Low, hindsight in the sample:** only markets that closed within 1 cent of a clean payoff are kept (29 of 1,186 dropped on test). Both arms share this.
11. **Low, dimensionality and cost:** 32 more inputs. Training ran at 199 to 210 steps/s against 504 to 583.
12. **Low, style:** `build_bars` and the `main` of `train.py` exceed 60 lines. Both did before this branch.

**Deviations from the plan:** the league rule (section 2.5). Sections marked post hoc, `risk.json`, `late_end.json` and
`odd_end_times.json` (made by an ad hoc script) were not planned.

## 4. Next steps

1. **Drop this idea.** Do not try other windows, priors or a reversed sign on this data.
2. **Find out when `end_date` is written** before building anything else on it. The clock in the observation
   depends on it. Comparing snapshots of two releases would show which values change after an event.
3. **Keep match questions for A/B tests**, with the league rule. Prices before a match are quiet, so the gate has real power.
   One more run is needed to see whether the baseline keeps trading here. It still loses, so it is not a good policy.
4. **Use new test markets.** These 800 are now used. 357 eligible test candidates were left over by the sampler's limits.
5. **Give the job a Hugging Face account token.** Anonymous downloads were rate limited several times again.
6. **Owner decisions still open:** merge the leak fix, and choose the default fill settings.

## Reproduce

```
export PYTHONPATH=.:scripts
R=docs/daily_plans/results_20270102
python scripts/build_combo_sample_20270102.py --report $R/sample.json   # writes data/dev0102, data/test0102
python scripts/combo_gate_20270102.py --out $R/gate.json
scripts/run_ab_20270102.sh
python scripts/combo_eval_20270102.py --split val --out $R/val.json
python scripts/combo_gate_20270102.py --split test --out $R/gate_test.json
python scripts/combo_eval_20270102.py --split test --out $R/test.json
python scripts/combo_eval_20270102.py --split test --min-fill-usd 100 --out $R/test_100usd.json
python scripts/combo_risk_20270102.py --out $R/risk.json
python scripts/combo_late_end_20270102.py --out $R/late_end.json
```

Raw results: `docs/daily_plans/results_20270102/`. Plan: `docs/daily_plans/plan_current.md`.
