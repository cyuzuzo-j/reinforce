# Evaluation: 2026-12-25, `taker_size_skew`

**Reviewer verdict: DO NOT MERGE the feature into the default observation set.** All three
rejection rules fixed in the plan were triggered, and the validation relation has the
**opposite sign** to the hypothesis. No leak or bug that invalidates the metrics was found.

Two results matter beyond this feature:

1. **There is still no usable baseline.** A baseline-only pilot tried three training
   settings. Policies trained with costs rarely trade. Policies trained without the spread
   trade, and then lose 17 to 31 % per market on validation. More exploration is not the fix.
2. **Five seeds are too few at this level of noise.** The candidate looks significantly
   worse across markets, but not across seeds (section 2.4).

## 1. Context and overview

The feature asks whether the large taker orders are on the other side from the small ones,
over the past 24 one-hour bars:

```
T_t   = net tokens bought by takers / tokens traded       (large trades count more)
C_t   = net trades bought by takers / number of trades    (every trade counts once)
out_t = (T_t - C_t) * n / (n + 10),   n = trades in the window
```

Positive means the large tickets buy YES. It is 0 if all trades have the same size or the
same direction. The hypothesis was that large takers are better informed, so prices follow
them: a **positive** relation with later returns. No earlier feature used trade counts or
sizes. Enable it with `--extra-features taker_size_skew`. No parameter changed after seeing results.

**Also on this branch**, used by both arms:
- The leak fix (e1319f0) and opt-in fill settings of the previous runs, cherry-picked
  unchanged. The leak fix **changes defaults**, so review it separately.
- Bar columns `taker_net_tokens` (from the 2026-12-24 branch) and `taker_net_trades` (new).

## 2. Metrics

### 2.1 Setup

| Split | Period | Markets |
|---|---|---|
| Train | created from 2025-06-01, ended before validation starts (2026-02-19) | 1080 |
| Validation | the 20 % of dev markets that start last, ended by 2026-03-31 | 296 (227 events) |
| Test (scored once) | created from 2026-09-08, ended by 2026-12-15 | 265 (253 events) |

- **Data:** real Polymarket trades, release 2026-12-23. Dev and test share no market or
  event. 105 dev markets that overlapped validation in time were dropped.
- **Training:** SB3 PPO (PyTorch, not RLlib) through `scripts/train.py`, 122,880 steps,
  5 seeds per arm, final model scored.
- **Costs when scoring:** 1 cent plus 10 bps on each fill, none at settlement, no fill in
  idle bars. Both arms were *trained* without the 1 cent (section 2.3).
- **Earlier experiments on the same data:** none on the test period. One on the dev period
  (`taker_imbalance`, on a smaller sample).

All 300 tests pass, 15 of them for this feature. They found no look-ahead, which is evidence
and not proof. The perturbation test runs on bars and on raw trades, and catches three
planted leaks. An environment test confirms that the feature at t is paired with a fill at
the open of t+1. The project configures no linter. New files pass default `ruff`, and the 47
older warnings elsewhere remain. None of the three debugging attempts was needed.

### 2.2 Validation information coefficient: rule 1 triggered

Rank correlation with `close_{t+h} - open_{t+1}`, 95 % intervals from resampling events.
"Partial" controls for price, 1/8/32/168-bar returns, guessed-direction flow and
yesterday's `taker_imbalance`. "Mid" removes the bid-ask bounce.

| Horizon, partial IC | Train, raw | Train, mid | Validation, raw | Validation, mid |
|---|---|---|---|---|
| 1 bar | -0.012 [-0.017, -0.007] | -0.009 [-0.014, -0.005] | -0.017 [-0.029, -0.005] | -0.015 [-0.026, -0.003] |
| 8 bars | -0.002 [-0.013, 0.008] | -0.016 [-0.026, -0.005] | -0.034 [-0.066, -0.002] | -0.037 [-0.067, -0.007] |
| **24 bars (rule)** | +0.000 [-0.018, 0.017] | -0.019 [-0.037, -0.003] | **-0.048 [-0.106, 0.008]** | **-0.062 [-0.122, -0.005]** |

The rule required a positive value. Small tickets, if anything, did slightly better than
large ones. This is **not** evidence for a reversed feature: that hypothesis was formed
after seeing these numbers, and no return test of it was made.

### 2.3 Pilot: choosing a baseline that trades

Baseline only, 3 seeds, validation only. The rule fixed in the plan was: take the setting
with the most seeds that trade in at least 20 % of markets.

| Training setting | Markets traded, % (seeds 0 / 1 / 2) | Mean return, % |
|---|---|---|
| A: as in the last run | 17 / 9 / 5 | -1.9 / 0.0 / -0.4 |
| B: `--ent-coef 0.05` | 11 / 18 / 29 | -0.1 / -0.7 / -0.9 |
| **C: `--half-spread 0` (chosen)** | 0 / 91 / 47 | 0.0 / -30.7 / -16.8 |

The rule looked at activity and not at returns, so it chose the setting that loses most.
Baseline seeds 0 to 2 in the A/B are these pilot runs, not retrained.

### 2.4 Test split: rules 2 and 3 triggered

One unit of cash per market, one deterministic episode each.

| Run (seeds 0 / 1 / 2 / 3 / 4) | Mean return, % | Sharpe (markets) | Sharpe (daily, annualised) | Markets traded, % |
|---|---|---|---|---|
| Baseline | 0 / -18.6 / -18.8 / -19.7 / 0 | 0 / -0.11 / -0.33 / -0.38 / 0 | 0 / -3.2 / -9.0 / -11.6 / 0 | 0 / 92 / 42 / 40 / 0 |
| Candidate | 0 / -26.7 / -22.1 / -1.3 / -33.1 | 0 / -0.42 / -0.28 / -0.12 / -0.52 | 0 / -12.8 / -9.1 / -4.1 / -12.5 | 0 / 75 / 81 / 2 / 91 |
| Buy and hold | 5.1 [-36, 72] | 0.01 | 0.4 | 100 |
| Random | -43 to -48 | -0.79 to -0.56 | -15.9 to -13.3 | 88 to 90 |

| Candidate minus baseline | Test | Validation |
|---|---|---|
| Mean return, pp (rule 2) | **-5.2 [-10.0, -0.9]** | -2.9 [-6.8, 0.6] |
| Sharpe (markets) | -0.10 [-0.18, -0.01] | -0.06 [-0.14, 0.02] |
| Sharpe (daily) | -2.9 [-3.7, -0.1] | -2.6 [-4.8, 0.5] |
| Seeds with higher Sharpe (rule 3) | **2 of 5, needed 4** | 1 of 5 |

- **Do not read this as "the feature hurts".** The intervals cover the choice of markets
  only. The gap by seed is 0 / -8 / -3 / +18 / -33 pp, so its standard error across seeds is
  8.3 pp, larger than the gap itself.
- The gap mostly tracks which seeds happen to trade. No trained policy makes money, and the
  ones that lose least are the ones that do not trade.
- 3 of 5 baseline seeds trade in at least 20 % of markets. That just meets the plan's
  minimum for calling the A/B informative.

## 3. Case against merging

**Start from the loss.** The agent learns "follow the large tickets" and goes all-in on YES
because one trader bought a large block. The block was a hedge, a wash trade or an exit from
a NO position, and the market settles at NO. This needs a thin market where one order
outweighs the rest. That is common: one trade exceeds half of the 24-hour volume in 9 % of dev
bars and 19 % of test bars. At prices of 0.3 to 0.9 on test, a fall of over 20 cents in 24
hours followed 17 % of bars above +0.4, against 7 % of balanced ones (only 123 bars, and on
dev there was no difference: 7.0 % against 7.2 %).

Findings from reviewing the diff, by severity:

1. **High: wrong sign, no usable information** (section 2.2).
2. **High: the A/B cannot isolate the feature.** Every active policy loses, and seed noise
   exceeds the gap (section 2.4).
3. **High: both arms are trained and scored under different costs.** Setting C hides the
   spread during training, so policies over-trade when it is charged. This follows from the
   pilot rule and affects both arms, but absolute returns say little about the project.
4. **Medium, order splitting:** one large order that hits several makers appears as several
   trades. This understates large tickets and pulls the feature toward 0. The dataset has
   transaction hashes that could merge them. This was known in the plan and not fixed.
5. **Medium, non-stationarity:** the feature's mean falls from 0.055 on dev to 0.017 on test,
   its standard deviation from 0.27 to 0.21. Windows without any trade rise from 2 % to 15 %.
6. **Medium, collinearity:** rank correlation on train is 0.56 with `taker_imbalance`, 0.37
   with guessed-direction flow and -0.20 with price.
7. **Medium, survival:** the IC excludes the last 24 bars of each market, including the
   settlement jump. RL returns include it. Only markets that resolved cleanly are sampled,
   and `end_date` comes from a later snapshot. 89 % of early-active test markets were
   dropped for having fewer than 33 bars. Both arms share all of this.
8. **Medium, assumed costs:** the 1 cent half-spread is an assumption. Consecutive opposite
   prints suggest a median of 0.5 cents. Order size and market impact are ignored.
9. **Low, dimensionality and cost:** 32 more slow-moving inputs. Training ran at about 120
   steps/s against 800, because the environment rebuilds the full history on every step.
10. **Low, sample size:** the plan allowed 400 test markets, and only 265 passed the filters.

**Deviations from the plan:** none in the feature, data, splits or rules. The A/B runner uses
five workers instead of four, which changes no result. After scoring, `build_bars` was
shortened to meet the 60-line limit. Bars are identical on all 265 test markets.

## 4. Next steps

1. **Pause RL feature A/Bs.** Three runs in a row could not isolate a feature. The pilot
   suggests that the baseline has no edge that survives costs, so it learns to trade
   unprofitably or not at all.
2. **Check that edge directly.** Fit a simple regression on the existing features for the
   24-bar return after costs, on train, and score it on validation. If it cannot beat
   costs, adding features to PPO will not help.
3. **If an A/B is run again, count seeds as the unit.** With a seed spread of about 19 pp,
   five pairs can only detect gaps of roughly 23 pp or more. Caching features per episode
   would make more seeds affordable.
4. **Do not flip the sign on this data.** If small-against-large flow is revisited, merge
   split orders by transaction hash first, fix the sign in advance, and use new markets.
5. **Use a new test period.** Markets created from 2026-09-08 to 2026-12-15 are now used.
6. **Owner decisions still open:** merge the leak fix, and choose the default fill settings.

## Reproduce

```
export PYTHONPATH=.
R=docs/daily_plans/results_20261225
scripts/build_data_20261225.sh        # wait for it to finish before training
python scripts/skew_ic_20261225.py --out $R/ic.json
scripts/run_ab_20261225.sh pilot
python scripts/skew_eval_20261225.py --split val --pilot --out $R/pilot.json
scripts/run_ab_20261225.sh ab C
python scripts/skew_eval_20261225.py --split test --out $R/test.json
python scripts/skew_risk_20261225.py --out $R/risk.json
```

Raw results: `docs/daily_plans/results_20261225/`. Plan: `docs/daily_plans/plan_20261225.md`.
