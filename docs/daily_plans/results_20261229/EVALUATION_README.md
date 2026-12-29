# Evaluation: 2026-12-29, `repeat_taker_flow`

**Reviewer verdict: DO NOT MERGE the feature into the default observation set.** All three
rejection rules fixed in the plan were triggered. No leak or bug that invalidates the
metrics was found.

Two results matter beyond this feature:

1. **`taker_direction` in `trades.parquet` cannot be trusted.** It contradicts the taker's own
   order in 82 % of 31,935 fills checked (one block of July 2026, `taker_label_check.txt`). A
   taker who buys YES is often recorded as selling NO. The YES-view `side` that earlier runs
   used is not affected, but opening flow cannot be told from closing flow with this table.
2. **The gate has little power on short validation splits.** Its interval here is 0.41 wide,
   against 0.07 on train.

## 1. Context and overview

The feature asks which side the takers who *keep coming back* are on:

```
n(w, b) = YES tokens bought minus sold by taker wallet w in bar b
R_b     = sum of n(w, b) over wallets with a net of the same sign in any of bars b-24 .. b-1
out_t   = sum(R, bars t-23 .. t) / (sum(volume_tokens, bars t-23 .. t) + 200)
```

It runs from -1 to 1. Positive means returning wallets buy YES. 0 means no evidence of repeated
flow. The hypothesis was that informed traders split their orders over hours, so prices follow
them: a **positive** relation with later returns. It is the first feature to use wallets. Enable
it with `--extra-features repeat_taker_flow`. No parameter was changed after seeing results.

**Also on this branch**, used by both arms:
- The leak fix and opt-in fill settings of earlier runs, cherry-picked unchanged. The leak fix
  **changes defaults**, so review it separately.
- Bar columns `taker_net_tokens` and `repeat_net_tokens` (`wallet_flow.py`). They are NaN if the
  data has no wallets, and the feature then raises an error instead of returning zeros.
- An optional `history_bars` attribute that shortens the history a feature receives.

## 2. Metrics

### 2.1 Setup

| Split | Period | Markets, one per event |
|---|---|---|
| Train | created from 2026-06-01, ended before validation starts (2026-08-25) | 635 |
| Validation | the 20 % of dev markets that start last, scheduled to end by 2026-09-30 | 183 |
| Test (scored once, plus the planned 100-dollar repeat) | created from 2026-10-01, scheduled to end before 2026-12-22 | 423 |

- **Data:** real Polymarket trades, release 2026-12-24, random markets of all kinds. 95 dev markets
  that overlapped validation in time were dropped.
- **Training:** SB3 PPO (PyTorch, not RLlib) through `scripts/train.py`, 122,880 steps, 5 seeds per
  arm, final model scored.
- **Costs:** 0.5 cents plus 10 bps on each fill in training and scoring, none at settlement, no
  fill in idle bars. 0.5 cents is also the median half-spread measured on dev. Order size and
  market impact are ignored.
- **Earlier experiments on the same data:** none on these test markets. Three scored other
  markets from overlapping months, and four did so for months in the dev period.

All 300 tests pass, 15 of them for this feature. They found no look-ahead, which is evidence and
not proof. The perturbation tests change bars and raw trades, wallets included, and catch four
planted leaks. An environment test confirms that the feature at t is paired with a fill at the
open of t+1. The project configures no linter. New files pass default `ruff`, and 45 warnings
remain in older files. None of the three debugging attempts was needed. A line-order mistake
in `spaces.py` was found by the tests and fixed before validation.

### 2.2 Validation gate: rule 1 triggered

Returns run from the next open to 24 bars later, or to the payoff. Only bars whose next bar trades
are used. Controls are price, p(1-p), four past returns, life left and total taker imbalance.
Intervals are 95 % and resample markets.

| Slope on the feature | Train | Validation |
|---|---|---|
| **24 bars (rule 1)** | +0.004 [-0.029, 0.039] | **+0.076 [-0.137, 0.277]** |
| Same, fill bar trades at least 100 dollars | -0.013 [-0.070, 0.036] | +0.153 [-0.132, 0.448] |
| 8 bars | +0.002 [-0.014, 0.020] | +0.050 [-0.055, 0.152] |
| 1 bar | +0.003 [0.000, 0.006] | -0.001 [-0.015, 0.015] |
| Share of simulated fair markets that would pass | 1.5 % | 3.5 % |

| Buying YES when a linear forecast exceeds 1.2 cents, validation | Net return |
|---|---|
| Controls | -0.1 cents [-8.2, 8.1] |
| **Controls and feature (rule 1)** | **+1.6 cents [-6.4, 8.9]** |

The train slope is the more informative one. Even at the top of its interval, a feature value one
standard deviation (0.21) higher adds 0.8 cents, less than the 1.2 cents a round trip costs.

### 2.3 Test split: rules 2 and 3 triggered

One unit of cash per market, one deterministic episode each.

| Run (seeds 0 / 1 / 2 / 3 / 4) | Mean return, % | Sharpe (markets) | Sharpe (daily, annualised) | Markets traded, % |
|---|---|---|---|---|
| Baseline | 0.1 / 4.4 / 6.8 / 0.1 / 0 | 0.02 / 0.08 / 0.05 / 0.00 / 0 | 0.7 / 3.2 / 2.2 / 0.1 / 0 | 4 / 57 / 71 / 25 / 0 |
| Candidate | 0.2 / 5.5 / -0.4 / -3.1 / 0.1 | 0.04 / 0.04 / -0.04 / -0.04 / 0.01 | 1.0 / 1.8 / -1.3 / -1.0 / 0.2 | 4 / 79 / 13 / 61 / 11 |
| Buy and hold | 4.1 [-11.7, 22.0] | 0.02 | 1.0 | 100 |
| Random | -19 to -7 | -0.23 to -0.05 | -9.0 to -2.3 | 83 to 87 |

| Candidate minus baseline | Test | Test, no fill under 100 dollars | Validation |
|---|---|---|---|
| Mean return, percentage points (rule 2) | **-1.8 [-4.7, 1.1]** | **-0.1 [-2.5, 2.7]** | -6.7 [-19.7, 1.3] |
| Same, without the 5 largest gaps | -2.2 | -1.8 | -2.9 |
| Sharpe (markets) | -0.03 [-0.10, 0.02] | +0.01 [-0.05, 0.06] | +0.05 [-0.03, 0.09] |
| Sharpe (daily) | -1.1 [-2.6, 0.5] | +0.1 [-1.7, 1.7] | +1.1 [-1.4, 2.5] |
| Seeds won: higher Sharpe **and** trades in 20 % of markets (rule 3) | **0 of 5, needed 4** | 1 of 5 | 1 of 5 |

- By seed the test gap is +0.1 / +1.2 / -7.2 / -3.1 / +0.1 percentage points, standard error 1.5.
- 3 of 5 baseline seeds trade in at least 20 % of test markets. That just meets the plan's minimum
  for calling the A/B informative, but only 2 of 5 do in the other two columns.
- **The positive baseline returns are not an edge.** Buy and hold also has a positive mean on this split, and the
  interval of every baseline return includes 0 at the main settings. In the 100-dollar repeat one
  of ten trained policies (baseline seed 1) has an interval just above 0, as chance can produce.
- Two baseline seeds earned about +30 % on validation, nearly all from purchases below 5 cents.

## 3. Case against merging

**Start from the loss.** One wallet buys YES every hour for a day, the feature reads high, and the
agent goes all-in. The wallet was a hedger, a bot, or someone averaging down, and the market
settles at NO. This needs a market that one trader dominates, which is normal here: the largest
wallet makes a median 24 % of a market's taker volume. It could also
be faked with repeated small buys in a thin market, although that cost was not measured. After values above 0.3,
24-hour falls of more than 20 cents followed 7.8 % of bars on dev and 8.8 % on test, about as often
as rises of that size (7.5 % and 8.7 %), so the feature gave no useful direction.

Findings from reviewing the diff, by severity:

1. **High: no detectable edge** in means, before the A/B is even considered (section 2.2).
2. **High: the A/B cannot isolate the feature.** Seeds differ mostly in how often they trade.
3. **Medium, unstable sign:** the mean 24-hour return after values above 0.1 is +0.9 cents on dev and
   -1.4 on test. After values below -0.3 it is -1.3 and +1.7. No intervals were computed for these.
4. **Medium, low power on validation:** 2,480 usable bars in 183 markets. A moderate real effect
   would not have been detected there.
5. **Medium, wallets are not traders:** one trader can use many wallets, which hides splitting, and
   market-making bots return every hour without a view. 12 % of dev volume and 13 % of test volume
   comes from wallets active in at least 10 % of markets. They were not filtered out.
6. **Medium, survival:** 2,776 of 3,689 active dev candidates and 5,688 of 6,111 on test were
   dropped for having under 33 bars, so the results describe unusually long-lived markets. Both
   arms share this.
7. **Medium, intervals are too narrow:** they treat events as independent, but many markets share
   a driver, such as several Bitcoin price questions.
8. **Medium, sampling uses the final snapshot** for scheduled ends, and keeps only markets that
   closed within 1 cent of a clean payoff.
9. **Low, collinearity:** rank correlation is 0.42 on dev and 0.44 on test with total taker
   imbalance. All controls together explain 23 % and 26 % of the feature's variance.
10. **Low, mixed meaning of 0:** the feature is exactly 0 in 47 % of dev and 51 % of test bars, for
    "nobody returned" and "nobody traded" alike.
11. **Low, dimensionality and cost:** 32 more inputs. Training ran at 271 to 293 steps/s against 761
    to 885.

**Deviations from the plan:** 913 dev and 423 test markets instead of up to 1200 and 600, because
fewer passed the filters.

## 4. Next steps

1. **Do not retune the window, memory or prior.** The train slope is flat, so there is nothing to
   tune towards.
2. **Do not build features on `taker_direction`, `maker_direction` or `nonusdc_side`** to separate
   opening from closing trades. That needs the taker's own order from `orderfilled.parquet`.
3. **Set a minimum power for the gate.** Compute the interval width on train before training, and
   enlarge the validation split if an effect of one round-trip cost could not be seen.
4. **Keep the activity condition in rule 3.** Without it, two candidates that trade in 4 % and 11 % of
   markets would have counted as wins.
5. **Do not trust the RL comparison** until most seeds trade. This is unchanged from earlier runs.
6. **Use new test markets.** These 423 are now used.
7. **Owner decisions still open:** merge the leak fix, and choose the default fill settings.

## Reproduce

```
export PYTHONPATH=.
R=docs/daily_plans/results_20261229
for s in dev test; do python scripts/build_wallet_sample_20261229.py --split $s --out data/${s}29; done
python scripts/repeat_gate_20261229.py --out $R/gate.json
scripts/run_ab_20261229.sh
python scripts/repeat_eval_20261229.py --split val --out $R/val.json
python scripts/repeat_eval_20261229.py --split test --out $R/test.json
python scripts/repeat_eval_20261229.py --split test --min-fill-usd 100 --out $R/test_100usd.json
python scripts/repeat_risk_20261229.py --out $R/risk.json
```

Raw results: `docs/daily_plans/results_20261229/`. Plan: `docs/daily_plans/plan_20261229.md`.
