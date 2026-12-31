# Evaluation: 2026-12-31, `open_position_gain`

**Reviewer verdict: DO NOT MERGE the feature into the default observation set.** All three
rejection rules fixed in the plan were triggered. No leak or bug that invalidates the metrics
was found.

Three results matter beyond this feature:

1. **Rebuilding every wallet's entry price adds almost nothing to a VWAP.** The feature has a rank
   correlation of 0.98 to 0.99 with "price minus the average price since listing", which needs no
   wallets.
2. **A sample without weather is possible.** Excluding weather, "up or down" and match questions by
   their text gave 1,500 dev and 800 test markets that no earlier real-data test had scored.
3. **The A/B is uninformative again.** 1 of 5 baselines trades in 20 % of test markets.

## 1. Context and overview

The feature asks how far the price is above the entry price of the positions still open:

```
B, S  = YES tokens wallet w bought and sold so far, as taker or maker (buying NO = selling YES)
n     = B - S
c     = average price of w's buys if n > 0, of its sales if n < 0
H_t   = sum of |n| over wallets        C_t = sum of |n| * c        (all trades up to the end of bar t)
out_t = (close_t * H_t - C_t) / (H_t + 200)
```

It runs from -1 to 1. Positive means YES holders sit on gains and NO holders on losses. The
hypothesis was the disposition effect: holders sell winners too early and keep losers, so prices
react too little and then drift, a **positive** relation with later returns. Enable it with
`--extra-features open_position_gain`. No parameter was changed after seeing results.

**Also on this branch**, used by both arms:
- The leak fix and opt-in fill settings of earlier runs, cherry-picked unchanged. The leak fix
  **changes defaults**, so review it separately.
- `open_positions.py` and two bar columns, `open_tokens` and `open_cost`. They are NaN if the data
  has no wallets, and the feature then raises an error instead of returning zeros.
- An optional `history_bars` attribute that shortens the history a feature receives.

## 2. Metrics

### 2.1 Setup

| Split | Period | Markets (events) |
|---|---|---|
| Train | created from 2026-05-01, ended before validation starts (2026-08-06) | 915 (693) |
| Validation | the 30 % of dev markets that start last, scheduled to end by 2026-09-30 | 450 (352) |
| Test (scored once, plus the planned 100-dollar repeat) | created from 2026-10-01, scheduled to end before 2026-12-22 | 800 (609) |

- **Data:** real Polymarket trades, release 2026-12-24, 1h bars. No event is in two splits. 135 dev
  markets that overlapped validation in time were dropped.
- **Training:** SB3 PPO (PyTorch, not RLlib) through `scripts/train.py`, 122,880 steps, 5 seeds per
  arm, final model scored.
- **Costs:** 0.5 cents plus 10 bps on each fill in training and scoring, none at settlement, no
  fill in idle bars. The median half-spread was 0.2 cents on train and 0.5 on validation. Order
  size and market impact are ignored.
- **Earlier experiments on the same data:** none on these test events. Five earlier runs scored
  other markets from the test months, and several used other markets from the dev months.

All 301 tests pass, 16 of them for this feature. They found no look-ahead, which is evidence and not
proof. The perturbation tests change or remove later bars and later raw trades, and catch five planted
leaks, one built from the future return. An environment test confirms that the feature at t is
paired with a fill at the open of t+1. The columns match a separate wallet-by-wallet calculation.
The project configures no linter. New files pass default `ruff`, and the 5 warnings in the edited
modules are also on `main`. None of the three debugging attempts was used.

### 2.2 Validation gate: rule 1 triggered

Returns run from the next open to 24 bars later, or to the payoff. Only bars whose next bar trades
are used. Controls are price, p(1-p), four past returns, life left, taker imbalance and the VWAP gap.
Intervals are 95 % and resample events.

| Slope on the feature | Train | Validation |
|---|---|---|
| **24 bars (rule 1)** | +0.100 [-0.101, 0.337] | **-0.138 [-0.373, 0.112]** |
| Same, fill bar trades at least 100 dollars | +0.235 [-0.110, 0.655] | -0.291 [-0.762, -0.011] |
| 8 bars | +0.020 [-0.079, 0.113] | -0.034 [-0.171, 0.119] |
| 1 bar | -0.008 [-0.033, 0.015] | +0.001 [-0.032, 0.046] |
| Share of simulated fair markets that would pass | 6.0 % | 4.5 % |

| Buying YES when a linear forecast exceeds 1.2 cents, validation | Net return |
|---|---|
| Controls | -2.7 cents [-4.1, -0.4] |
| **Controls and feature (rule 1)** | **-3.0 cents [-4.7, -0.5]** |

**Power:** the top of the validation interval still allows 1.5 cents per standard deviation of the
feature, slightly more than a round trip. A small real effect is not excluded by this table alone.

**The VWAP control does not hide a signal.** It overlaps so much with the feature that it widens the
intervals. Without it (post hoc, `risk.json`) the slope is narrow and flat: -0.005 [-0.059, 0.053]
on dev and +0.018 [-0.085, 0.098] on test. The top of the dev interval is worth 0.6 cents per
standard deviation, half a round trip.

### 2.3 Test split: rules 2 and 3 triggered

One unit of cash per market, one deterministic episode each.

| Run (seeds 0 / 1 / 2 / 3 / 4) | Mean return, % | Sharpe (markets) | Sharpe (daily, annualised) | Markets traded, % |
|---|---|---|---|---|
| Baseline | -0.6 / -0.3 / 0 / 0.05 / 0.01 | -0.03 / -0.04 / 0 / 0.06 / 0.04 | -1.1 / -2.7 / 0 / 1.4 / 2.2 | 22 / 6 / 0 / 4 / 0.3 |
| Candidate | -2.1 / 0 / -10.2 / 0 / -1.0 | -0.10 / 0 / -0.11 / 0 / -0.08 | -5.9 / 0 / -4.2 / 0 / -3.2 | 27 / 0 / 21 / 0 / 6 |
| Buy and hold | -19.9 [-32.8, -5.9] | -0.10 | -3.8 | 100 |
| Random | -33 to -19 | -0.25 to -0.04 | -6.2 to -0.6 | 91 to 92 |

| Candidate minus baseline | Test | Test, no fill under 100 dollars | Validation |
|---|---|---|---|
| Mean return, percentage points (rule 2) | **-2.5 [-3.5, -1.0]** | **-0.7 [-1.0, -0.3]** | -2.9 [-3.8, -1.8] |
| Same, without the 5 largest gaps | -3.4 | -0.6 | -3.0 |
| Sharpe (markets) | -0.06 [-0.12, -0.03] | -0.04 [-0.07, -0.01] | -0.08 [-0.14, -0.03] |
| Sharpe (daily) | -2.6 [-3.5, -0.7] | -1.5 [-2.4, 0.1] | -2.4 [-3.9, -0.3] |
| Seeds won: higher Sharpe **and** trades in 20 % of markets (rule 3) | **0 of 5, needed 4** | 0 of 5 | 0 of 5 |

- **Do not conclude that the feature is harmful.** The intervals resample events, not seeds. By seed
  the test gap is -1.4 / +0.3 / -10.2 / -0.1 / -1.0 percentage points, with a standard error of 2.0.
- Seed 2 makes most of the gap. It bought in 171 markets and lost over 90 % in 100 of them. Buys
  below 5 cents account for 72 % of its loss.
- 1 of 5 baselines and 2 of 5 candidates trade in at least 20 % of test markets. The plan's minimum was
  3 baselines, so the A/B says little about the feature. The gate carries the evidence.

## 3. Case against merging

**Start from the loss.** A market climbs from 30 to 70 cents. Everyone who bought early is in profit,
the feature reads high, and the agent goes all-in expecting more drift. Then the event is decided
the other way and YES settles at 0. This needs only a late reversal after a run-up. After values above
0.2, 24-hour falls of more than 20 cents followed 15 % of bars on dev and 18 % on test, about as often
as rises of that size (17 % and 16 %). The mean move was -0.2 cents [-3.4, 3.0] on dev and -2.8
[-8.6, 1.9] on test. The feature finds volatile markets, not a direction.

Findings from reviewing the diff, by severity:

1. **High: redundant.** The VWAP gap alone explains 95 % of its variance on dev and 94 % on test.
   The plan listed this as a control but did not make it a reason to stop before training.
2. **High: no detectable edge**, with or without that control (section 2.2).
3. **High: the A/B cannot isolate the feature.** Seeds differ mostly in how much they trade.
4. **Medium, unstable sign:** the 24-bar slope is positive on train, and negative on validation and on
   test (-0.156 [-0.442, 0.086]).
5. **Medium, the wrong kind of holder:** a median 54 % of volume on dev (200 markets) is still open
   when trading stops. Many traders simply hold to the payoff, and the effect needs them to sell early.
6. **Medium, positions are approximate:** splits, merges and transfers of tokens are not in the data,
   one trader can use many wallets, and the entry price averages over a wallet's closed round trips.
7. **Medium, capacity:** 53 % of fill bars after values above 0.2 trade under 100 dollars on dev,
   and 68 % on test.
8. **Medium, survival and hindsight in sampling:** 636 of 4,724 active dev candidates and 282 of 1,701
   on test were dropped for having under 33 bars. Scheduled ends and question texts come from the final snapshot, and
   only markets that closed within 1 cent of a clean payoff are kept. Both arms share this.
9. **Medium, intervals may be too narrow:** events are treated as independent, but many share a driver,
   such as several Bitcoin price questions.
10. **Low, non-stationarity:** the feature's standard deviation is stable (0.118 on dev, 0.125 on test),
    but its rank correlation with price rises from 0.43 to 0.55.
11. **Low, dimensionality and cost:** 32 more inputs. Training ran at 286 to 306 steps/s against 774 to
    916, and a live agent would need every fill with both wallets.

**Deviations from the plan:** none in the rules. The slopes without the VWAP control, the tail counts
and the open share of volume are post hoc.

## 4. Next steps

1. **Drop this idea and do not retune the prior.** A different entry-price rule would stay
   close to the VWAP gap too.
2. **Add a redundancy check before training:** stop if existing inputs or simple
   controls explain more than 90 % of a new feature. It would have ended this run after the 42-second gate.
3. **Reuse this sampler** (`build_position_sample_20261231.py`). It had 4,088 eligible dev and 1,419 test
   candidates, so about 600 test markets are unused. Add this run's 800 test markets to the scored list first.
4. **Stop running this A/B until a baseline trades.** This is unchanged from earlier runs and
   needs the owner's agreement, because the task requires training.
5. **Give the job a Hugging Face account token.** The host warned that anonymous downloads from this address are near
   their limit and may be blocked. It throttled this run once.
6. **Owner decisions still open:** merge the leak fix, and choose the default fill settings.

## Reproduce

```
export PYTHONPATH=.
R=docs/daily_plans/results_20261231
python scripts/build_position_sample_20261231.py --report $R/sample.json   # writes data/dev31, data/test31
python scripts/position_gate_20261231.py --out $R/gate.json
scripts/run_ab_20261231.sh
python scripts/position_eval_20261231.py --split val --out $R/val.json
python scripts/position_eval_20261231.py --split test --out $R/test.json
python scripts/position_eval_20261231.py --split test --min-fill-usd 100 --out $R/test_100usd.json
python scripts/position_risk_20261231.py --out $R/risk.json
```

Raw results: `docs/daily_plans/results_20261231/`. Plan: `docs/daily_plans/plan_current.md`.
