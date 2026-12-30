# Evaluation: 2026-12-30, `informed_taker_flow`

**Reviewer verdict: DO NOT MERGE the feature into the default observation set.** All three
rejection rules fixed in the plan were triggered. No leak or bug that invalidates the metrics
was found.

> **Most of this sample is weather markets.** "Highest temperature in city X" questions make up
> 77 % of dev and 86 % of test markets, because the plan allowed scheduled lives from 2 days. This
> was noticed only after scoring. The slope is also flat in the other markets (section 2.2), but
> they are few.

Three results matter beyond this feature:

1. **Some takers really are skilled.** Wallets picked on two months of trades earned 1.1 to 1.9
   cents per token in the *next* month, in each of four months. Other rated wallets lost 0.8 to 1.6.
2. **An hourly agent cannot copy them.** From their own price to the next open they gain 0.18
   cents. What follows is not distinguishable from zero.
3. **The A/B is uninformative again.** None of the 10 policies trades in 20 % of test markets.

## 1. Context and overview

The feature asks which side the takers with a profitable record are on. For a market created in
month M, a wallet's record is built from its trades in months M-2 and M-1:

```
pnl(w, m)  = sum of sign * tokens * (last price of m before month M - trade price)
r(w, e)    = pnl / tokens traded, over the markets of event e
skilled(w) = at least 20 events and t-statistic of r at least 2
S_b        = YES tokens bought minus sold by skilled takers in bar b
out_t      = sum(S, bars t-23 .. t) / (sum(volume_tokens, bars t-23 .. t) + 200)
```

It runs from -1 to 1. Positive means skilled takers buy YES. 0 means no evidence of skilled flow.
The hypothesis was that prices follow them: a **positive** relation with later returns. It is the
first feature to use what a wallet did in *other* markets. Enable it with
`--extra-features informed_taker_flow`. No parameter was changed after seeing results.

**Also on this branch**, used by both arms:
- The leak fix and opt-in fill settings of earlier runs, cherry-picked unchanged. The leak fix
  **changes defaults**, so review it separately.
- `wallet_skill.py` and a bar column `skilled_net_tokens`. It is NaN if the data has no wallet
  records, and the feature then raises an error instead of returning zeros.
- An optional `history_bars` attribute that shortens the history a feature receives.

## 2. Metrics

### 2.1 Setup

| Split | Period | Markets, one per event |
|---|---|---|
| Train | created from 2026-06-01, ended before validation starts | 1,013 |
| Validation | the 30 % of dev markets that start last, scheduled to end by 2026-09-30 | 450 |
| Test (scored once, plus the planned 100-dollar repeat) | created from 2026-10-01, scheduled to end before 2026-12-22 | 800 |

- **Data:** real Polymarket trades, release 2026-12-24. 37 dev markets that overlapped validation
  were dropped. Dev and test share no event.
- **Training:** SB3 PPO (PyTorch, not RLlib) through `scripts/train.py`, 122,880 steps, 5 seeds per
  arm, final model scored.
- **Costs:** 0.5 cents plus 10 bps on each fill in training and scoring, none at settlement, no
  fill in idle bars. 0.5 cents is also the median half-spread measured on dev. Order size and
  market impact are ignored.
- **Earlier experiments on the same data:** none on these test events. Four earlier runs scored
  other markets from the test months, and several used other markets from the dev months.

All 306 tests pass, 22 of them for this feature. They found no look-ahead, which is evidence and not
proof. The perturbation tests change bars, the market's raw trades, and the trades behind the wallet
records. They catch five planted leaks. An environment test confirms that the feature at t is
paired with a fill at the open of t+1. The project configures no linter. New files pass default
`ruff`, and the older warnings in the three edited modules remain. None of the three debugging
attempts was needed.

### 2.2 Validation gate: rule 1 triggered

Returns run from the next open to 24 bars later, or to the payoff. Only bars whose next bar trades
are used. Controls are price, p(1-p), four past returns, life left and total taker imbalance.
Intervals are 95 % and resample markets.

| Slope on the feature | Train | Validation |
|---|---|---|
| **24 bars (rule 1)** | -0.041 [-0.133, 0.047] | **+0.128 [-0.077, 0.361]** |
| Same, fill bar trades at least 100 dollars | -0.066 [-0.197, 0.071] | +0.293 [0.070, 0.553] |
| 8 bars | +0.003 [-0.036, 0.042] | +0.117 [0.007, 0.229] |
| 1 bar | +0.005 [0.000, 0.011] | +0.010 [-0.003, 0.024] |
| Placebo: rated wallets with t below 2 | +0.014 [-0.048, 0.080] | -0.094 [-0.289, 0.103] |
| Share of simulated fair markets that would pass | 2.5 % | 1.5 % |

| Buying YES when a linear forecast exceeds 1.2 cents, validation | Net return |
|---|---|
| Controls | -0.3 cents [-1.5, 1.2] |
| **Controls and feature (rule 1)** | **-0.4 cents [-1.6, 1.1]** |

**Do not pick the two validation rows with an interval above 0.** At 100 dollars train has the
opposite sign, and at 8 bars it is flat. Measured post hoc, the 100-dollar slope is +0.106
[-0.032, 0.264] on test and +0.002 [-0.099, 0.113] on all of dev.

| Post hoc, 24-bar slope | Dev | Test |
|---|---|---|
| Weather markets | -0.027 [-0.147, 0.115], 1,157 markets | +0.027 [-0.130, 0.196], 689 |
| Other markets | -0.003 [-0.088, 0.083], 343 markets | +0.027 [-0.089, 0.158], 111 |

### 2.3 Why it fails: the edge is used up first

Average gain in cents per trade, by market and bar, on dev (post hoc, `decay.json`):

| Takers | Own price to next open | Next open to 24 bars later |
|---|---|---|
| Skilled | **+0.18 [0.12, 0.25]** | +0.18 [-0.68, 1.00] |
| Rated, not skilled | -0.29 [-0.34, -0.25] | +0.31 [-0.23, 0.89] |
| Too little record | -0.45 [-0.51, -0.38] | +0.10 [-0.52, 0.66] |

Only the first column separates the groups. Part of it may be better execution, not better
forecasts, and this table cannot tell the two apart. A round trip costs the agent about 1.2 cents.

### 2.4 Test split: rules 2 and 3 triggered

One unit of cash per market, one deterministic episode each.

| Run (seeds 0 / 1 / 2 / 3 / 4) | Mean return, % | Sharpe (markets) | Sharpe (daily, annualised) | Markets traded, % |
|---|---|---|---|---|
| Baseline | 0 / 0 / 0.5 / 0.2 / 0.1 | 0 / 0 / 0.06 / 0.02 / 0.01 | 0 / 0 / 3.4 / 1.2 / 0.4 | 0 / 0 / 1 / 7 / 9 |
| Candidate | 0.1 / -0.1 / 0 / 0.7 / 0.1 | 0.06 / -0.03 / 0 / 0.05 / 0.06 | 1.7 / -2.1 / 0 / 2.9 / 2.7 | 2 / 1 / 0 / 5 / 2 |
| Buy and hold | 2.3 [-26.5, 39.0] | 0.00 | 0.3 | 100 |
| Random | -36 to -19 | -0.29 to -0.04 | -15.8 to -2.3 | 92 to 94 |

| Candidate minus baseline | Test | Test, no fill under 100 dollars | Validation |
|---|---|---|---|
| Mean return, percentage points (rule 2) | **-0.01 [-0.37, 0.36]** | **-0.32 [-0.66, -0.01]** | -0.11 [-0.55, 0.33] |
| Same, without the 5 largest gaps | -0.07 | -0.19 | -0.07 |
| Sharpe (markets) | +0.01 [-0.02, 0.05] | -0.01 [-0.04, 0.02] | +0.01 [-0.03, 0.05] |
| Sharpe (daily) | +0.0 [-1.1, 1.8] | -1.3 [-1.9, 1.0] | +1.4 [-1.1, 2.8] |
| Seeds won: higher Sharpe **and** trades in 20 % of markets (rule 3) | **0 of 5, needed 4** | 0 of 5 | 0 of 5 |

- By seed the test gap is +0.07 / -0.12 / -0.51 / +0.53 / +0.00 percentage points, standard error 0.17.
- **0 of 5 baseline seeds** trade in 20 % of test markets, below the plan's minimum of 3. The A/B
  therefore says nothing about the feature.
- Candidate seeds 0 and 4 have return intervals just above 0. They trade in 2 % of markets and earn
  0.1 %. Do not quote their Sharpe ratios.

## 3. Case against merging

**Start from the loss.** A group of wallets had two good months in summer temperature markets. In
autumn they buy one outcome together, the feature reads high, and the agent goes all-in an hour
later at the price they moved. The forecast changes, or they sell to the followers, and the YES
settles at 0. This needs a change of season or a crowded signal. After values above 0.3,
24-hour falls of more than 20 cents followed 23 % of bars on dev and 25 % on test, against rises of
that size in 14 % and 15 %. The mean move was -0.5 and -3.0 cents (no intervals computed).

Findings from reviewing the diff, by severity:

1. **High: no usable edge** at the prices the agent can get (sections 2.2 and 2.3).
2. **High: the sample is mostly one kind of market.** The plan should have checked the mix of
   questions before fixing the life range. Do not generalise the result to longer markets.
3. **High: the A/B cannot isolate the feature**, because the policies hardly trade.
4. **Medium, intervals are too narrow:** they treat events as independent, but one weather system
   moves several cities on the same day.
5. **Medium, luck among the skilled:** 4 to 5 % of rated wallets pass on dev, while about 2 % would
   pass by chance. A large share, perhaps half, has no skill.
6. **Medium, non-stationarity:** skilled takers make 12 % of volume on dev and 23 % on test. The
   standard deviation of the feature rises from 0.16 to 0.19. Values above 0.1 double from 9 % to 17 % of bars.
7. **Medium, records can be bought:** one trader can spread losses over other wallets and keep one
   clean record. This was not measured.
8. **Medium, survival:** 16,341 of 20,491 active dev candidates were dropped for having under 33
   bars. Both arms share this.
9. **Medium, sampling uses the final snapshot** for scheduled ends, which also decides which markets
   count towards a record, and keeps only markets that closed within 1 cent of a clean payoff.
10. **Low, collinearity:** rank correlation with total taker imbalance is 0.46 on dev and 0.53 on
    test. All controls explain 25 % and 35 % of its variance.
11. **Low, operations:** a live agent would need a monthly scan of every trade on the exchange.
12. **Low, dimensionality and cost:** 32 more inputs. Training ran at about 190 steps/s against 460.

**Deviation from the plan:** the next-open breakdown, weather split and test slopes are post hoc additions. The sampler counts bars from two timestamps instead of building them, and gave the same
selection as the old code on simulated data.

## 4. Next steps

1. **Do not retune the threshold, window or prior.** The skill is real, but it is gone within the
   hour, so these settings are not the problem.
2. **If the idea is revisited, change the bar size, not the feature.** Measure on dev, before any
   training, how much of the skilled takers' gain is left 1, 5 and 15 minutes after their trade. Stop
   if less than a round trip (1.2 cents) remains. The +0.18 cents seen here makes that likely.
3. **Check the mix of question types before fixing a sample,** and cap or stratify weather markets.
4. **Stop running this A/B until a baseline trades.** Use the gate alone. This needs the owner's
   agreement, because the task requires training.
5. **Use new test markets.** These 800 are now used. Unscored markets with a life of 7 days or more
   may be nearly exhausted: yesterday's run found 423 of the 600 it wanted. A newer release would help.
6. **Owner decisions still open:** merge the leak fix, and choose the default fill settings.

## Reproduce

```
export PYTHONPATH=.
R=docs/daily_plans/results_20261230
python scripts/build_skill_sample_20261230.py --report $R/sample.json   # writes data/dev30, data/test30
python scripts/skill_persistence_20261230.py --out $R/persistence.json
python scripts/informed_gate_20261230.py --out $R/gate.json
scripts/run_ab_20261230.sh
python scripts/informed_eval_20261230.py --split val --out $R/val.json
python scripts/informed_eval_20261230.py --split test --out $R/test.json
python scripts/informed_eval_20261230.py --split test --min-fill-usd 100 --out $R/test_100usd.json
python scripts/skill_decay_20261230.py --out $R/decay.json
python scripts/informed_risk_20261230.py --out $R/risk.json
python scripts/informed_subgroups_20261230.py --out $R/subgroups.json
```

Raw results: `docs/daily_plans/results_20261230/`. Plan: `docs/daily_plans/plan_20261230.md`.
