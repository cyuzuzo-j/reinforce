# Evaluation: 2026-12-23, `path_consistency`

**Reviewer verdict: DO NOT MERGE the feature into the default observation set.** All three
rejection rules fixed in the plan were triggered. No leak or bug that invalidates the
metrics was found.

Two results matter beyond this feature:

1. **With realistic fills, PPO mostly learns not to trade.** 4 of 10 policies never trade
   on the test split. The rest trade in 12 to 30 % of markets and none earns a return
   distinguishable from zero.
2. **The opt-in fill settings behave sensibly** (`--half-spread 0.01 --no-idle-fills`).
   Random trading loses 50 to 60 % per test market, and the below-5-cent profits that
   dominated the previous run are gone.

## 1. Context and overview

The feature asks whether the past week's move came from many small steps or a few jumps:

```
p_t   = clip(close_t, 0.005, 0.995)
up_t  = upticks   larger than 0.0005 in bars t-167 .. t
dn_t  = downticks larger than 0.0005 in bars t-167 .. t
out_t = (up_t - dn_t) / (up_t + dn_t + 10)
```

Sizes are ignored, so a steady climb from 0.30 to 0.70 can reach 0.94, while one jump of
the same size gives 0.09. The hypothesis ("Frog in the Pan") was that traders under-react to news
arriving in small pieces, so consistent paths keep drifting. The 10 pulls short histories
to 0, which correctly means "no evidence of direction". Enable it with
`--extra-features path_consistency`. No parameter changed after seeing results.

**Also on this branch**, used by both arms:
- The leak fix from `claude/sweet-lamport-3cd518` (clock, split, sampling), cherry-picked
  unchanged as its own commit. It **changes defaults**, so review it separately.
- Two fill settings, off by default: a spread per fill, and no fills in bars without trades.

## 2. Metrics

### 2.1 Setup

| Split | Period | Markets |
|---|---|---|
| Train | created from 2024-06-01, ended by 2025-06-30 | 376 |
| Validation | first trades 2025-06-30 to 2025-09-22 | 100 |
| Test (scored once) | created from 2025-10-08, ended by 2026-03-30 | 273 (248 events) |

- **Data:** real Polymarket trades, 1h bars. Dev and test share no market or event.
- **Training:** SB3 PPO through `scripts/train.py`, 122,880 steps, 5 seeds per arm, final model.
- **Costs:** 1 cent plus 10 bps on each fill, none at settlement.
- **Earlier experiments on the same data:** none on this test period. The previous run
  tested on 2025-06 to 2025-09, which is development data here.

All 296 tests pass, 14 of them new. They found no look-ahead, which is evidence and not
proof. The perturbation test catches three planted leaks, and an environment test confirms
that the feature at t is paired with a fill at the open of t+1. The project configures no
linter. New files pass default `ruff`; the 47 older warnings elsewhere remain. None of the
three debugging attempts was needed.

### 2.2 Validation information coefficient: rule 1 triggered

Rank correlation with `close_{t+h} - open_{t+1}`, 95 % intervals from resampling events.
"Partial" controls for price, 1/8/32/168-bar returns and the 32-bar version of the feature.

| Horizon | Train, plain | Train, partial | Validation, plain | Validation, partial |
|---|---|---|---|---|
| 1 bar | +0.008 [-0.000, 0.016] | -0.002 [-0.009, 0.006] | -0.000 [-0.018, 0.019] | -0.010 [-0.027, 0.007] |
| 8 bars | +0.005 [-0.014, 0.023] | -0.004 [-0.022, 0.012] | +0.037 [-0.007, 0.085] | -0.001 [-0.042, 0.038] |
| **24 bars (rule)** | +0.018 [-0.017, 0.053] | -0.000 [-0.031, 0.031] | +0.053 [-0.020, 0.137] | **-0.010 [-0.082, 0.056]** |

Restricting to bars whose next bar trades, or to bars with a full 168-bar window, does not
produce a partial IC whose interval excludes 0 either.

### 2.3 Test split: rules 2 and 3 triggered

One unit of cash per market, one deterministic episode each.

| Run (seeds 0 / 1 / 2 / 3 / 4) | Mean return, % | Sharpe (markets) | Sharpe (daily, annualised) | Markets traded |
|---|---|---|---|---|
| Baseline | 0.6 / -0.3 / 1.2 / 0 / 0.6 | 0.03 / -0.01 / 0.06 / 0 / 0.03 | 0.6 / -0.2 / 1.7 / 0 / 0.8 | 56 / 76 / 32 / 0 / 54 |
| Candidate | 0 / 0 / -1.1 / 0 / 1.2 | 0 / 0 / -0.05 / 0 / 0.03 | 0 / 0 / -1.0 / 0 / 0.8 | 0 / 0 / 71 / 0 / 82 |
| Buy and hold | -30.5 | -0.25 | -4.1 | |
| Random | -59 / -54 / -50 / -57 / -60 | -0.95 to -0.60 | -16.0 to -11.6 | |

| Candidate minus baseline | Test | Validation |
|---|---|---|
| Mean return, pp (rule 2) | **-0.4 [-1.8, 1.0]** | +0.0 [-2.5, 2.7] |
| Sharpe (markets) | -0.03 [-0.09, 0.03] | -0.02 [-0.11, 0.05] |
| Sharpe (daily) | -0.64 [-1.46, 0.57] | -0.55 [-1.82, 0.78] |
| Seeds with higher Sharpe (rule 3) | **1 of 5, needed 4** | 2 of 5 |

- The one winning seed wins by never trading while its baseline lost slightly.
- Every run's own interval for mean return includes 0, in both arms.
- Intervals cover the choice of markets, not the choice of seeds.
- Validation returns were computed before the test run, to check the scorer. Nothing was
  changed because of them.

## 3. Case against merging

**Start from the loss.** The agent goes all-in on a YES token that has ticked up all week.
The feature reads high because nothing has jumped yet. Then one headline settles the
market at NO and the stake is gone. This needs a scheduled or sudden binary event at the end of
a quiet climb, which is common here. When the feature was between 0.1 and 0.3, the price
fell more than 20 cents within 24 hours in 4.6 % of train bars and 6.3 % of validation
bars, against 1.5 % for both near zero. Part of that is mechanical, because high readings
come with high prices, which have further to fall. The feature counts steps, so it
cannot warn about jump size.

Findings from reviewing the diff, by severity:

1. **High: no incremental information** (section 2.2).
2. **High: the A/B has little power over the feature itself.** Three of five candidate
   policies never trade, against one of five baselines. Five seeds cannot show whether the
   feature causes that. The result says "no benefit seen", not "proven harmless".
3. **Medium, collinearity:** rank correlation on train is 0.60 with the 168-bar return, 0.50
   with the 32-bar version and 0.42 with price. It is largely slow momentum.
4. **Medium, incomplete window:** only 54 % of train and 48 % of validation decision bars
   have a full week of history. Before that it measures the path since listing.
5. **Medium, survival in the IC:** the 24-bar target needs 24 more bars, so the last day of
   each market, including the settlement jump, is excluded. The RL returns do include it.
6. **Medium, hindsight in the sample:** only markets that resolved cleanly to YES or NO
   are included. Both arms share this.
7. **Medium, assumed costs:** the 1-cent spread is an assumption, not a measurement. It is
   too high for liquid markets with 0.1-cent ticks and too low for thin ones. Order size
   and market impact are ignored.
8. **Low, non-stationarity:** the feature's mean moves from -0.030 on train to -0.057 on
   validation, against a standard deviation of about 0.10.
9. **Low, dimensionality:** 32 more inputs that barely change within a window.
10. **Low, cost:** training ran at about 180 steps/s against 900, because the environment
    rebuilds the full history on every step for any extra feature.
11. **Low, deviation from the plan:** when history is shorter than a return control's
    horizon, that control uses the change since listing, so short markets are not dropped.

## 4. Next steps

1. **Find out why policies stop trading before adding features.** With honest costs, the
   baseline itself has no edge, so an A/B on top of it measures mostly noise. Check whether
   a cost curriculum or a simple supervised target can produce a baseline that trades and
   does not lose.
2. **Screen features by validation partial IC first, and train only those that pass.** The
   gate gave the same answer in under a minute that training took about 20 minutes to give.
3. **Stop testing trailing price-path features.** This one and `logit_channel_position` both
   have a partial IC of zero on real data. Try information outside the price path, such as
   sibling markets of the same event.
4. **Owner decisions:** merge the leak fix, and decide whether the stricter fills should be
   the default. Results without both are not comparable with these.
5. **Use a new test period** (created from 2026-04 onwards). This one has now been used.

## Reproduce

```
export PYTHONPATH=.
python scripts/build_sample.py --n-markets 500 --start 2024-06-01 --end 2025-09-30 --max-days 45 --out data/dev
python scripts/build_sample.py --n-markets 300 --start 2025-10-08 --end 2026-03-31 --max-days 45 --out data/test
scripts/run_ab_20261223.sh
python scripts/path_ic_20261223.py --out ic.json
python scripts/path_eval_20261223.py --split test --out test.json
```

Raw results: `docs/daily_plans/results_20261223/`. Plan: `docs/daily_plans/plan_20261223.md`.
