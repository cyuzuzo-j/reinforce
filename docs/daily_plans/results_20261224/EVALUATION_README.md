# Evaluation: 2026-12-24, `taker_imbalance`

**Reviewer verdict: DO NOT MERGE the feature into the default observation set.** All three
rejection rules fixed in the plan were triggered. No leak or bug that invalidates the
metrics was found.

Three results matter beyond this feature:

1. **The baseline does not trade.** 4 of 5 baseline policies and 2 of 5 candidates made no
   trade on the test split. The RL comparison therefore says very little about the feature.
2. **Bid-ask bounce imitates a fade signal.** On validation it explains nearly all of the
   1-bar effect and about 30 % of the 24-bar one. Flow features need this check.
3. **The two previous real-data runs used wrong timestamps.** The publisher reports that in
   the 2026-12-14 release about 29 % of fills before December 2025 were off by more than 5
   minutes, by up to 23.3 hours. This run uses the corrected 2026-12-23 release. The
   earlier runs were not repeated, so the effect on them is unknown.

## 1. Context and overview

The feature is the share of net taker buying in the past day's volume, in tokens:

```
net_t = tokens bought by takers - tokens sold by takers, in bar t (YES view)
out_t = sum_24(net)_t / (sum_24(volume_tokens)_t + 200)
```

It runs from -1 (takers only sell YES) to +1 (takers only buy). It is the first feature
to use the true trade direction (`side`). Earlier ones guessed it from price changes. The hypothesis was
that takers overpay for speed, so prices drift back: a **negative** relation with later
returns. The 200 tokens pull thin histories to 0, which correctly means "no evidence of
pressure". Enable it with `--extra-features taker_imbalance`. Neither parameter was changed
after seeing results.

**Also on this branch:**
- A new bar column `taker_net_tokens`. It is NaN when the side is unknown, and the feature
  then raises an error instead of returning zeros.
- Used by both arms: the leak fix e1319f0, cherry-picked unchanged, and the opt-in fill
  settings of the 2026-12-23 run. The leak fix **changes defaults**, so review it separately.
- `build_sample.py` reads the corrected release, keeps `side`, and uses less memory.

## 2. Metrics

### 2.1 Setup

| Split | Period | Markets |
|---|---|---|
| Train | created from 2025-06-01, ended before validation starts | 438 |
| Validation | the 20 % of dev markets that start last, ended by 2026-03-31 | 120 |
| Test (scored once) | created from 2026-04-08, ended by 2026-08-31 | 392 (380 events) |

- **Data:** real Polymarket trades, 1h bars. Dev and test share no market or event. 42 dev
  markets that overlapped validation in time were dropped.
- **Training:** SB3 PPO (PyTorch, not RLlib) through `scripts/train.py`, 122,880 steps,
  5 seeds per arm, final model scored.
- **Costs:** 1 cent plus 10 bps on each fill, none at settlement, no fill in idle bars.
- **Earlier experiments on the same data:** none on this test period. Dev includes the
  test periods of the two previous runs.

All 298 tests pass, 14 of them for this feature. They found no look-ahead, which is
evidence and not proof. The perturbation test runs on bars and on raw trades, and catches
three planted leaks. An environment test confirms that the feature at t is paired with a
fill at the open of t+1. The project configures no linter. New files pass default `ruff`,
and the older warnings elsewhere remain. One of three debugging attempts was used:
training was restarted from scratch after a data rebuild overwrote its input
(`debug_log.md`).

### 2.2 Validation information coefficient: rule 1 triggered

Rank correlation with `close_{t+h} - open_{t+1}`, 95 % intervals from resampling events.
"Partial" controls for price, 1/8/32/168-bar returns and the same formula with direction
guessed from price changes. "Mid" moves each print to the middle of the market's spread.

| Horizon, partial IC | Train, raw | Train, mid | Validation, raw | Validation, mid |
|---|---|---|---|---|
| 1 bar | +0.005 [-0.003, 0.012] | +0.006 [-0.002, 0.015] | -0.024 [-0.045, -0.004] | -0.001 [-0.023, 0.018] |
| 8 bars | -0.007 [-0.023, 0.009] | +0.007 [-0.010, 0.023] | -0.045 [-0.095, -0.002] | -0.019 [-0.064, 0.020] |
| **24 bars (rule)** | -0.019 [-0.047, 0.007] | -0.003 [-0.032, 0.024] | **-0.067 [-0.152, 0.007]** | **-0.048 [-0.134, 0.024]** |

- The sign matches the hypothesis on validation, and the raw interval only just includes 0.
  On train, with five times as many events, the bounce-adjusted value is about zero.
- One of the extra cuts is significant on validation: -0.108 [-0.201, -0.024] for bars
  whose next bar trades. It was not part of the rule, train does not confirm it (-0.024
  [-0.054, 0.007]), and it uses raw prices.

### 2.3 Test split: rules 2 and 3 triggered

One unit of cash per market, one deterministic episode each.

| Run (seeds 0 / 1 / 2 / 3 / 4) | Mean return, % | Sharpe (markets) | Sharpe (daily, annualised) | Markets traded, of 392 |
|---|---|---|---|---|
| Baseline | 0 / 0 / 0 / 1.0 / 0 | 0 / 0 / 0 / 0.01 / 0 | 0 / 0 / 0 / 0.4 / 0 | 0 / 0 / 0 / 254 / 0 |
| Candidate | 0 / 0 / 0.1 / -0.5 / -0.4 | 0 / 0 / 0.01 / -0.01 / -0.04 | 0 / 0 / 0.2 / -0.2 / -1.0 | 0 / 0 / 20 / 205 / 27 |
| Buy and hold | 2.7 | 0.02 | 0.5 | 392 |
| Random | 1.0 / -14.4 / -6.6 / -19.1 / -13.0 | -0.15 to 0.00 | -5.1 to 0.1 | 342 to 354 |

| Candidate minus baseline | Test | Validation |
|---|---|---|
| Mean return, pp (rule 2) | **-0.4 [-2.6, 1.8]** | -1.0 [-3.2, 1.2] |
| Sharpe (markets) | -0.01 [-0.04, 0.03] | -0.03 [-0.08, 0.05] |
| Sharpe (daily) | -0.28 [-0.95, 0.67] | -0.47 [-1.95, 1.32] |
| Seeds with higher Sharpe (rule 3) | **1 of 5, needed 4** | 1 of 5 |

- Every trained policy's own interval for mean return includes 0.
- Seed 3 is the only one that trades a lot, in both arms. It loses over 90 % of the
  stake in about a quarter of the test markets, with or without the feature.
- Random trading lost about 50 % per market on validation, as it should. On test it lost
  less, and one seed gained 1 %, because a few entries below 5 cents paid off hugely.
  Averages here depend on such outliers.
- Intervals cover the choice of markets, not the choice of seeds.

## 3. Case against merging

**Start from the loss.** The agent learns "buy after heavy taker selling". Someone with
early news sells YES all day, the feature reads -0.8, and the agent goes all-in against
them. The market then settles at NO. This needs informed takers and thin makers, which is
normal just before a result becomes public. The feature cannot tell a panicking seller
from an informed one. Dev data does not show heavy selling to be riskier: at prices of 0.3
to 0.9 on train, a fall of over 20 cents in 24 hours followed 5.3 % of bars below -0.6,
against 9.9 % of balanced bars
(`risk.txt`). But bars within 24 hours of the last trade have no
target, so the final settlement jump is missing from those figures.

Findings from reviewing the diff, by severity:

1. **High: no reliable incremental information** (section 2.2).
2. **High: the A/B has almost no power.** With four idle baselines it mostly compares
   trading with not trading. It shows "no benefit seen", not "proven harmless".
3. **Medium, non-stationarity:** the 24-bar partial IC is -0.019 on train and -0.067 on
   validation. The market mix also shifts: about 0.6 % of 2026 test candidates pass
   the activity and length filters, against 7.5 % on dev. Most new listings are short
   sports markets.
4. **Medium, few independent cases:** the validation 24-bar IC rests on 54 events.
5. **Medium, survival in the IC:** the last day of each market is excluded, as above. The
   RL returns do include settlement.
6. **Medium, approximate bounce correction:** one full-sample spread per market. It may
   over- or under-correct when the spread changes. It is used in the diagnostic only.
7. **Medium, assumed costs:** the 1-cent half-spread is an assumption. Consecutive
   opposite prints suggest a median of 0.5 cents. Order size, market impact and
   exchange fee changes in 2026 are ignored.
8. **Medium, hindsight in the sample:** only markets that resolved cleanly are included,
   and `end_date` comes from a later snapshot. Both arms share this.
9. **Low, collinearity:** rank correlation on train is 0.47 with the guessed-direction
   version, 0.27 with the 32-bar return and 0.19 with price. Of the real-data features so
   far this is the least redundant, but the new part does not predict returns.
10. **Low, dimensionality and cost:** 32 more slow-moving inputs. Training ran at about 270
    steps/s against 1,000, because the environment rebuilds the full history on every step.

**Deviations from the plan:** the candidate pools were enlarged to reach the planned market
counts, before any result was seen. The previous run suggested sibling markets. That
was not done, because the leakage rules forbid state crossing between markets.
`build_bars` was split into helpers after training. Bars were identical on the 200 dev
markets checked.

## 4. Next steps

1. **Stop running A/Bs on this baseline until it trades.** This is the second run in which
   idle policies hid the answer. Find out why PPO collapses to "hold", for example with a
   spread that starts at 0 and rises during training, and require most seeds to trade on
   validation before testing any feature.
2. **Let the IC gate decide whether to train.** Here it took 24 seconds and gave the same
   verdict as the A/B.
3. **Keep the bounce-adjusted target** for every feature built from trades.
4. **Do not retune the 24-bar window on this data.** If the idea is revisited, test the
   unchanged feature on markets created from 2026-09 onwards, with more events.
5. **Owner decisions:** merge the leak fix, choose the default fill settings, and decide
   whether to repeat the 2026-12-22 and 2026-12-23 gates on corrected timestamps.

## Reproduce

```
export PYTHONPATH=.
scripts/build_data_20261224.sh        # wait for it to finish before training
python scripts/taker_ic_20261224.py --out ic.json
scripts/run_ab_20261224.sh
python scripts/taker_eval_20261224.py --split test --out test.json
```

Raw results: `docs/daily_plans/results_20261224/`. Plan: `docs/daily_plans/plan_20261224.md`.
