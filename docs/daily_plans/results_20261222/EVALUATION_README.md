# Evaluation: 2026-12-22, `implied_resolution_clock`

> **Update, same day:** real data is now available and the leak in section 3.1 is fixed.
> On real held-out markets the feature **passes** the offline gate it failed below on
> synthetic data. It has not been tested in RL there, so it stays opt-in.
> See `docs/evaluations/leak_fix_20261222/README.md`.

**Reviewer verdict: DO NOT MERGE into the default observation set.** The feature is
causal and tested, but it failed the offline gate fixed in the plan, and the RL A/B
shows no significant gain. All data is synthetic, because `huggingface.co` is still blocked (403).

Three findings matter more than the feature:

1. **The env has a look-ahead leak.** `time_to_resolution_frac` counts down to the last
   trade, which is unknown live (section 3.1). This affects every past result.
2. **`--initial-cash 1` helps the critic learn.** It is an existing flag and needs no code change (section 2.3).
3. **`make_synthetic_sample.py` is not a null dataset.** Its price drifts linearly toward
   the outcome, so earlier reports that called it "no planted signal" need rereading.

## 1. Context and overview

If a price p is a martingale settling at 0 or 1, the expected sum of all future squared
moves is p(1 - p). Dividing by the recent rate of squared moves gives an implied number
of bars until resolution:

```
d_t   = p_t - p_{t-1}
raw_t = rollmean_32(d_t^2)
qv_t  = max(raw_t + 2 rollmean_32(d_t d_{t-1}), 0.1 raw_t, tick^2 / 32)
out_t = clip( ln( p_t (1 - p_t) / qv_t / 32 ) / 2, -5, 5 )
```

The lagged term removes bid-ask bounce. Low values mean "resolving fast", high values
mean "idle". It gives no direction and is symmetric between YES and NO. Parameters were
fixed in the plan and not changed after seeing results.

It is registered through `register()` and opt-in with
`--extra-features implied_resolution_clock`. The observation grows from (32, 7) to (32, 8).

## 2. Metrics

### 2.1 Tests

264 tests pass, 23 of them new. They cover prefix invariance, a future shock,
forward-shifted targets (with a positive control that detects a planted leak), YES/NO
symmetry, recovery of a known horizon, bounce removal, imputation, and `check_env`.
New files are clean under `ruff --select E,F,W,I,B`. Debugging attempts used: 1 of 3.

### 2.2 Offline gate: FAILED

150 markets per dataset, split by `end_date` into 120 train and 30 held-out. Values are
rank ICs with 95 % intervals from resampling whole markets. "Partial" controls for
p(1-p), `hl_range`, `rv` and `range_noise_ratio`.

| Target (held-out) | Null data, partial IC | Trend data, partial IC |
|---|---|---|
| Forward variance, 8 bars **(gate)** | **-0.028 [-0.087, 0.027]** | -0.124 [-0.195, -0.043] |
| Bars actually left | +0.231 [0.111, 0.344] | -0.091 [-0.227, 0.032] |
| Next-bar return (expected 0) | -0.011 [-0.041, 0.020] | -0.007 [-0.027, 0.010] |

- The gate required an interval excluding 0 on both datasets. The null data fails it.
- Adding 32-bar means of `hl_range` and `rv` as controls also removes the trend-data
  result: -0.061 [-0.144, 0.024].
- The clock does track time left where its martingale assumption holds. On drifting
  prices that relationship disappears, and the raw IC reverses to -0.436.
- **The bounce correction hurt.** Without it, the partial IC with bars left on null data
  is higher (0.336 vs. 0.231). The correction adds more variance than it removes bias.
- On null *training* data the partial IC with next-bar return was +0.023 [0.009, 0.037].
  It changed sign on the hold-out. Many intervals were computed, so I treat it as chance.

### 2.3 RL A/B (`scripts/train.py`, SB3 PPO on PyTorch, 50k steps, 3 seeds)

**Trend data**, 30 held-out markets, one deterministic episode each:

| Run | Mean return | Episode Sharpe | Fills / market | Time in market |
|---|---|---|---|---|
| Flat | 0.0 % | 0.00 | 0 | 0 % |
| Buy and hold | -32.1 % | -0.41 | 1.0 | 100 % |
| Baseline s0 / s1 / s2 | 9.2 / 0.0 / 6.1 % | 0.52 / 0.00 / 0.39 | 2.1 / 0 / 10.3 | 39 / 0 / 37 % |
| With clock s0 / s1 / s2 | 7.5 / 4.5 / 7.1 % | 0.56 / 0.45 / 0.33 | 2.2 / 1.5 / 27.0 | 26 / 13 / 33 % |

Paired difference per market, clock minus baseline, averaged over seeds:
**return +1.2 pp [-3.2, 5.6], Sharpe +0.14 [-0.03, 0.31]. Neither is significant.**
The gap comes mostly from baseline seed 1, which never trades. The intervals cover
market variation only, not seed variation. Beating buy and hold means little here,
because the generator plants a drift.

**Reward scale**, baseline only, same data, steps and seeds:

| `--initial-cash` | Critic explained variance (s0 / s1 / s2) | Seeds that trade on the hold-out |
|---|---|---|
| 1000 (default) | 0.00 / 0.01 / 0.13 | 1 of 3 |
| 1 | 0.42 / 0.33 / 0.20 | 2 of 3 |

Explained variance is the mean of the last 5 updates. The critic improves on all three
seeds. The return difference is **not** significant (default minus rescaled: -4.2 pp
[-11.1, 2.2]), and one seed still collapses to flat, so this is a partial fix.

**Null data: RL results are void.** I built the generator as a zero-edge control, but its
additive print noise lets an all-in buyer profit from very low prices: about +62 % expected
per buy at p = 0.01. About 8 % of prints are below 0.02. Returns there (up to +67 %)
measure this flaw. They are kept in `rl_null.json` for the record only. The fair price
itself was verified as a martingale over 1,500 markets.

**Cost:** training ran at about 117 steps/s with the clock and 547 without, 4.7x slower.
Limiting the feature to the history tail did not fix this.

## 3. Adversarial review: the case against merging

**Which market makes this feature lose catastrophically?** Start from the loss: the agent
holds YES at 0.90, all-in, and the market resolves NO. What did the clock read just before?
The market had been quiet, so recent variation was near zero and the clock read "very far
from resolution, low risk". That is the moment of highest risk. The identity says variance
*must* still arrive, and a quiet market delivers it as **one jump**. The clock assumes
variance arrives smoothly at its recent rate. Scheduled events such as elections, court
rulings and match results break exactly that assumption, and they are much of Polymarket.
An agent that learns "high clock = safe to hold" is short jump risk with its whole bankroll.

### 3.1 The motivation exposes a problem in the env

The plan argued for a causal clock because the existing one is not causal. A market scheduled
to run 30 days whose trades stop after 100 hours produces 100 bars, and
`time_to_resolution_frac` reaches 0 at bar 100. Nobody could know that live. The effect on
past results has not been measured. It also biases today's A/B: the baseline already sees a
perfect clock, so a causal clock has little to add.

### 3.2 Other reasons to reject

1. **Non-stationarity.** The clock's sign against time left depends on whether the market
   drifts. A policy trained on one regime would misread the other.
2. **Collinearity.** On trend data it correlates -0.71 with a 32-bar mean of `hl_range` and
   -0.65 with p(1-p). On null data it correlates 0.54 with yesterday's `range_noise_ratio`.
3. **Noise in the estimate.** 32 squared returns give roughly 25 % sampling error before the
   bounce correction, which adds more.
4. **Tick size.** Near 0 or 1, moves are one tick or nothing, so the clock mostly measures
   the tick and its own floor.
5. **Dimensionality.** It adds 32 inputs with no demonstrated benefit.
6. **Weak evidence.** Three seeds and 30 synthetic markets cannot detect a small effect.

## 4. Next steps

1. **Fix `time_to_resolution_frac` first.** Use the scheduled `end_date` and the current bar
   time. This changes the meaning of the observation and invalidates old checkpoints, so it
   is left for the owner to decide. Then rerun the baseline.
2. **Provide real data.** Allow `huggingface.co` in the environment's network settings, or
   pre-stage `data/*.parquet`. No feature can be judged without it.
3. **Use `--initial-cash 1` in every run**, and find out why some seeds still collapse
   before adding features.
4. **Cache features per episode.** They are causal, so one computation at `reset()` is safe,
   and it should remove most of the 4.7x slowdown.
5. **Repair the null generator:** make print noise proportional to p(1 - p), and check that
   random and buy-low policies earn zero before using it for RL.
6. **Do not tune this feature on synthetic data.** If it is revisited after step 1, drop the
   bounce correction and test it *in place of* `time_to_resolution_frac`.

## Reproduce

```
python scripts/make_synthetic_sample.py --n-markets 150 --seed 0 --out data_synth/trend
python scripts/make_martingale_sample_20261222.py --n-markets 150 --seed 0 --out data_synth/null
python scripts/clock_gate_20261222.py --data-dir data_synth/null --out gate_null.json
./scripts/run_ab_20261222.sh
python scripts/paired_eval_20261222.py --data trend --out rl_trend.json
python scripts/paired_eval_20261222.py --data trend --arms cash1000 base --out rl_reward_scale.json
```

Raw results: `docs/daily_plans/results_20261222/`.
