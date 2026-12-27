# Evaluation: 2026-12-27, `event_sum_gap`

**Reviewer verdict: DO NOT MERGE the feature into the default observation set.** All three
rejection rules fixed in the plan were triggered. No leak or bug that invalidates the
metrics was found.

> **Do not quote the test gap of +3.9 percentage points (pp).** One purchase at 0.9 cents by
> one candidate seed produces nearly all of it. Without that market the gap is +0.4 pp [-1.0, 1.8].

Two results matter beyond this feature:

1. **Gaps between sibling prices are real, but the wrong leg closes them.** On dev the
   average gap was 9.5 cents. Over the next 24 hours the siblings rose by 7.0 cents and the
   traded market by 1.1. An agent that trades one market cannot collect this.
2. **The A/B is uninformative again.** Only 2 of 5 baselines and 1 of 5 candidates trade in at
   least 20 % of test markets.

## 1. Context and overview

In a `neg_risk` event exactly one listed outcome pays 1, so fair YES prices sum to 1:

```
S_t   = sum of the siblings' last trade prices at the end of bar t
age_t = hours since the stalest of these prices traded, own market included
out_t = clip(1 - p_t - S_t, -0.5, 0.5) * 2^(-age_t / 24)          p_t = close of bar t
```

Positive means this YES is cheap against its siblings. It is 0 when an outcome has never
traded, and it shrinks to 0 as quotes get old. The hypothesis was that traders who watch one
outcome leave stale orders in it: a **positive** relation with later returns. It is the first
feature to read other markets. Enable it with `--extra-features event_sum_gap`. No parameter
was changed after seeing results.

**Also on this branch**, used by both arms:
- The leak fix and opt-in fill settings of earlier runs, cherry-picked unchanged. The leak
  fix **changes defaults**, so review it separately.
- `event_book.py`: two bar columns with sibling quotes. If the data has no event information
  they are NaN, and the feature raises an error instead of returning zeros.
- An optional `tradable` column in `markets.parquet`, for siblings that only supply quotes.
- An optional `history_bars` attribute that shortens the history a feature receives.

## 2. Metrics

### 2.1 Setup

| Split | Period | Traded markets, one per event |
|---|---|---|
| Train | created from 2025-12-01, ended before validation starts (2026-03-06) | 533 |
| Validation | the 20 % of dev markets that start last, ended by 2026-03-31 | 149 |
| Test (scored once, plus the planned 1-cent repeat) | created from 2026-10-01, ended by 2026-12-22 | 517 |

- **Data:** real Polymarket trades, release 2026-12-24, `neg_risk` events with 3 to 30
  outcomes. 64 dev markets that overlapped validation in time were dropped.
- **Training:** SB3 PPO (PyTorch, not RLlib) through `scripts/train.py`, 122,880 steps,
  5 seeds per arm, final model scored.
- **Costs:** 0.5 cents plus 10 bps on each fill in training and scoring, none at settlement,
  no fill in idle bars. 0.5 cents is also the median half-spread measured on train. Order size
  and market impact are ignored.
- **Earlier experiments on the same data:** none on these test events. Two scored other
  markets from overlapping months, and several used parts of the dev period.

All 295 tests pass, 11 of them for this feature. They found no look-ahead, which is evidence
and not proof. The perturbation tests change bars and the raw trades of every market in the
event, and catch four planted leaks. An environment test confirms that the feature at t is
paired with a fill at the open of t+1. The project configures no linter. New files pass
default `ruff`, and the 47 older warnings elsewhere remain. None of the three debugging
attempts was needed.

### 2.2 Validation gate: rule 1 triggered

Returns run from the next open to 24 bars later, or to the payoff. Only bars whose next bar
trades are used. Intervals are 95 % and resample events.

| Test | Train | Validation |
|---|---|---|
| **Slope on the feature, with controls (rule 1)** | +0.034 [-0.079, 0.172] | **+0.268 [-0.128, 0.894]** |
| Same, quotes at most 2 hours old | -0.021 [-0.094, 0.051] | +0.088 [-0.213, 0.457] |
| Share of simulated fair markets that would pass | 4.5 % | 3.0 % |

| Buying YES when a linear forecast exceeds 1.2 cents, validation | Net return |
|---|---|
| Controls | -3.3 cents [-5.4, -1.3] |
| **Controls and feature (rule 1)** | **-3.0 cents [-5.0, -1.0]** |

The gate now rejects fair prices at the expected rate, which yesterday's rank IC did not.
The slope interval is wide, so a moderate effect is not excluded.

### 2.3 Test split: rules 2 and 3 triggered

One unit of cash per market, one deterministic episode each.

| Run (seeds 0 / 1 / 2 / 3 / 4) | Mean return, % | Sharpe (markets) | Sharpe (daily, annualised) | Markets traded, % |
|---|---|---|---|---|
| Baseline | 0 / 0.1 / -2.8 / -0.0 / -0.0 | 0 / 0.00 / -0.08 / -0.00 / -0.04 | 0 / 0.1 / -3.6 / -0.0 / -2.1 | 0 / 36 / 21 / 4 / 0.2 |
| Candidate | 0.1 / -0.2 / 18.0 / -0.2 / -1.1 | 0.00 / -0.02 / 0.05 / -0.03 / -0.04 | 0.2 / -0.9 / 2.2 / -1.2 / -1.9 | 4 / 9 / 1.5 / 3 / 26 |
| Buy and hold | 30.6 [-34, 122] | 0.03 | 1.7 | 100 |
| Random | -36 to -9 | -0.26 to -0.02 | -10.4 to -0.9 | 90 to 94 |

| Candidate minus baseline | Test | Test at 1 cent | Validation |
|---|---|---|---|
| Mean return, pp (rule 2) | **+3.9 [-0.7, 11.7]** | +2.8 [-0.4, 8.1] | -1.5 [-4.8, 1.5] |
| Sharpe (markets) | +0.02 [-0.03, 0.07] | +0.02 [-0.03, 0.08] | -0.05 [-0.11, 0.11] |
| Sharpe (daily) | +0.8 [-1.0, 2.6] | +1.0 [-0.9, 2.7] | -2.0 [-3.8, 4.3] |
| Seeds with higher Sharpe (rule 3) | **3 of 5, needed 4** | 3 of 5 | 2 of 5 |

- By seed the test gap is +0.1 / -0.3 / +20.8 / -0.2 / -1.1 pp, with a standard error of 4.2 pp.
- **The +20.8 is one trade.** Seed 2 bought at 0.9 cents in a bar that opened with three
  prints at 0.4 cents, worth 0.39 dollars in total. Two hours later it sold at 81.5 cents,
  a return of 8,949 %. The simulator fills any size at such a print
  (`outlier_check.txt`). Leaving the market out was decided after seeing the result.

## 3. Case against merging

**Start from the loss.** The YES looks 10 cents cheap, so the agent goes all-in. The feature is
wrong about which price is stale: news has already hit this market, and the siblings have not
traded since. They catch up, the gap disappears, and the agent holds the loser of the event.
This needs fast news and slow siblings, which is normal here: the stalest quote has a median
age of 10 hours on dev and 42 on test. After a feature value above 5 cents, 7.4 % of 24-hour
returns on test were falls over 20 cents (5.9 % on dev). A sizeable account would also find no depth,
because the largest gaps come from single small prints.

Findings from reviewing the diff, by severity:

1. **High: the gap closes in the other leg** (dev above). On test the siblings rose by 6.0
   cents and the traded market by 2.1, from a gap of 10.9. These moves are measured between last
   prints, so not even the 2.1 is a tradeable return.
2. **High: no detectable edge after costs** (section 2.2).
3. **High: unrealistic fills on thin prints.** Refusing fills in idle bars is not enough. One
   0.39-dollar print decided the headline number.
4. **High: the A/B cannot isolate the feature.** Most policies hardly trade.
5. **Medium, non-stationarity:** quotes are much staler on test, so the 24-hour half-life
   removes more of the signal. The feature's standard deviation falls from 0.047 to 0.039.
6. **Medium, sampling uses the final snapshot:** the number of outcomes and scheduled ends
   are read from the release and not as of listing. Sampled events never had an outcome
   created over a day after the first, so later additions play little role.
7. **Medium, survival:** 495 of 1,241 active dev candidates and 972 of 1,489 on test were dropped
   for having under 33 bars. Both arms share this.
8. **Medium, broken sums:** if no listed outcome wins, fair prices sum to less than 1 and the
   feature reads "cheap" to the end. This holds for 0.5 % of dev and 0.4 % of test events.
9. **Low, last prints are not quotes:** a print on the bid or ask moves the sum by half a spread
   per leg. Bid and ask data would be needed to separate that from a real gap.
10. **Low, mixed meaning of 0:** fair, stale and unknown look the same to the policy. Age
    is not passed as a separate input.
11. **Low, collinearity and dimensionality:** the controls explain only 2 % of the feature. It adds
    32 inputs, and training ran at about 250 steps/s against 700 to 900.

**In favour:** on test, returns after a value above 5 cents averaged +2.2 cents
[-0.2, 4.8] before costs. On validation the same group averaged -0.4 [-2.9, 2.6]. This is one of
several groups looked at, so it is not evidence of an edge.

**Deviations from the plan:** the samples have 746 and 517 events instead of up to 900 and
600, because fewer passed the filters.

## 4. Next steps

1. **Cap the order size by traded volume before the next A/B**, for example at a share of the
   tokens traded in the fill bar. The 2026-12-22 channel-position run was also
   decided by prices nobody could trade at. It changes the env, so the owner should agree.
2. **Do not retune this feature.** The half-life is not the problem. The direction of the
   catch-up is.
3. **The sibling data suggests the opposite trade:** buy the stale outcome after its siblings
   have moved. The part to test is the siblings' change *since this market last traded*. It
   needs new test events, and fills must be checked carefully, because stale markets
   rarely trade.
4. **Keep the mean-return gate and its fair-price check.** They took 19 seconds and
   gave the same verdict as the A/B.
5. **Do not run another feature A/B on this baseline** until most seeds trade.
6. **Owner decisions still open:** merge the leak fix, and choose the default fill settings.

## Reproduce

```
export PYTHONPATH=.
for s in dev test; do python scripts/build_event_sample_20261227.py --split $s --out data/$s; done
R=docs/daily_plans/results_20261227
python scripts/gap_gate_20261227.py --out $R/gate.json
scripts/run_ab_20261227.sh
python scripts/gap_eval_20261227.py --split val --out $R/val.json
python scripts/gap_eval_20261227.py --split test --out $R/test.json
python scripts/gap_eval_20261227.py --split test --half-spread 0.01 --out $R/test_1c.json
python scripts/gap_risk_20261227.py --out $R/risk.json
```

Raw results: `docs/daily_plans/results_20261227/`. Plan: `docs/daily_plans/plan_20261227.md`.
