# Evaluation: 2026-12-22 (second run), `logit_channel_position`

**Reviewer verdict: DO NOT MERGE into the default observation set.** Two of the three
rejection rules fixed in the plan were triggered.

> **The simulator's profits are not real, in either arm.** On the test split the candidate
> beats the baseline by 77 percentage points per market, but about 95 % of the simulated
> profit (audited on validation) comes from buying below 5 cents at prices nobody could
> trade at. With strict fills 7 of the 8 policies that trade lose, and the gap between the arms is
> +1 pp [-17, +21]. Section 2.4 has the details. Do not quote the test returns as an edge.

This is the first run on real Polymarket data. Three results matter beyond this feature:

1. **Hugging Face is reachable again.** The dataset moved to release folders, so
   `scripts/build_sample.py` gets a 404. `scripts/build_real_sample_20261222.py` works
   and fetches a purged sample in under a minute, once `markets.parquet` is downloaded.
2. **`SimulatedVenue` must be fixed before any other feature is tested.**
3. **`--mask-clock`** (new, off by default) removes the `time_to_resolution_frac` leak
   that the previous run found. Both arms here use it.

## 1. Context and overview

The feature is the position of the price inside its trailing 7-day range, in log-odds:

```
l_t   = logit(clip(close_t, 0.005, 0.995))
out_t = (2 l_t - max_168(l)_t - min_168(l)_t) / max(max_168(l)_t - min_168(l)_t, 0.2)
```

It runs from -1 (7-day low) to +1 (7-day high). The hypothesis was that traders anchor on
the recent range, so prices near the high keep rising. The policy sees only 32 bars, so a
168-bar range is new information. Warm-up (24 bars) is 0. Enable it with
`--extra-features logit_channel_position`. No parameter was changed after seeing results.

## 2. Metrics

### 2.1 Setup

| Split | Period | Markets |
|---|---|---|
| Train | 2024-01-02 to 2025-02-28 | 400 |
| Validation | 2025-03-08 to 2025-05-31 | 100 |
| Test (scored once) | 2025-06-08 to 2025-09-30 | 200 |

One market per event, 7-day gaps between splits, 1h bars. PPO through `scripts/train.py`,
200k steps, 5 seeds per arm, final model, fee 10 bps with no spread or slippage. No
earlier experiment was evaluated on this data. The earlier ones all used synthetic data.

All 256 tests pass, 15 of them new. They found no look-ahead, which is evidence and not
proof. The perturbation test catches three planted leaks, and an environment test confirms
that the feature at t is paired with a fill at the open of t+1. The project configures no
linter. New files pass default `ruff`. The repository's 46 existing warnings are untouched.
One of three debugging attempts was used (`debug_log.md`).

### 2.2 Validation information coefficient: rule 1 triggered

Rank correlation with `close_{t+h} - open_{t+1}`, 95 % intervals from resampling markets.
"Partial" controls for price level, 1/8/32-bar returns and the same channel on 32 bars.

| Horizon | Train, plain | Train, partial | Validation, plain | Validation, partial |
|---|---|---|---|---|
| 8 bars | -0.067 [-0.082, -0.053] | +0.007 [-0.005, 0.019] | -0.074 [-0.102, -0.050] | +0.002 [-0.023, 0.023] |
| **24 bars (rule)** | -0.050 [-0.077, -0.024] | +0.010 [-0.013, 0.032] | -0.083 [-0.129, -0.043] | **+0.000 [-0.040, 0.037]** |

The plain correlation has the opposite sign to the hypothesis, and it disappears once
simpler variables are controlled for. The feature adds no measurable linear information.

### 2.3 Test split, default simulator

Mean return per market, one unit of cash per market. Sharpe (markets) is the mean over the
spread across markets. Sharpe (daily) is for the equal-weight portfolio, annualised.

| Run (seeds 0 / 1 / 2 / 3 / 4) | Mean return, % | Sharpe (markets) | Sharpe (daily) | Time in market, % |
|---|---|---|---|---|
| Baseline | 21 / 0 / 122 / 0 / 36 | 0.10 / 0 / 0.21 / 0 / 0.19 | 2.4 / 0 / 5.6 / 0 / 4.5 | 0 / 0 / 14 / 0 / 35 |
| Candidate | 76 / 169 / 144 / 102 / 73 | 0.14 / 0.11 / 0.09 / 0.21 / 0.15 | 3.4 / 2.8 / 2.5 / 5.1 / 3.6 | 46 / 78 / 42 / 11 / 49 |
| Buy and hold | 17 | 0.05 | 0.6 | 100 |

| Candidate minus baseline | Fee 10 bps | Fee 100 bps |
|---|---|---|
| Mean return, pp (rule 2) | +77 [8, 163] | +46 [0.3, 101] |
| Sharpe (markets) | +0.04 [-0.01, 0.10] | +0.07 [0.00, 0.12] |
| Sharpe (daily) | +0.96 [-0.04, 1.84] | +1.72 [0.10, 2.11] |
| Seeds with higher Sharpe (rule 3) | **3 of 5, needed 4** | 5 of 5 |

- Rule 2 passes and rule 3 fails. The fee of 100 bps was planned as a secondary check, so
  its 5 of 5 does not replace rule 3.
- **Five of the 200 markets produce the whole gap.** Without them it is -0.9 pp. The median
  market is 21 pp worse with the feature.
- The candidate loses over 90 % of its cash in 44 % of episodes, the baseline in 10 %.
- Two baseline seeds never trade. Much of the gap compares trading with not trading.
- Intervals cover the choice of markets, not the choice of seeds.

### 2.4 Why these returns are not real

I replayed all ten policies on the validation markets, trade by trade. This check was added
after seeing the test returns, and it does not reuse the test split. The strict venue fills
only in bars that traded, buying at the bar high and selling at the low.

| Validation | Baseline | Candidate |
|---|---|---|
| Share of default-venue profit from entries below 5 cents | 95 % | 96 % |
| Share of default-venue profit from entries in bars with no trade | 50 % | 75 % |
| Mean return by seed, default, % | -1 / 0 / 229 / 0 / 70 | 503 / 82 / 46 / 98 / 34 |
| Mean return by seed, strict, % | -1 / 0 / -53 / 0 / -27 | -23 / -30 / -8 / -24 / +9 |
| Candidate minus baseline, default | | +93 pp [-11, 268] |
| Candidate minus baseline, strict | | **+1 pp [-17, 21]** |

The default venue fills any order at the next bar's first print, or at the last known price
if nothing traded. At 1 cent, one tick between bid and ask is a very large return, and the
agent collects it repeatedly with its full bankroll. A percentage fee barely touches this.
The strict venue is deliberately harsh, and the policies were not trained under it. The
truth lies between the two, so the size of any real effect is unknown.

## 3. Case against merging

**Start from the loss.** The account is all-in on a YES token at a 7-day high, and the
market gaps to near zero on one headline. The feature read +1, "strong", right up to the
gap. That takes a market with a scheduled or sudden public event: a ruling, a match, a
withdrawal. On validation, buying above +0.9 (entry of at least 5 cents) lost over half the
stake within 24 hours in 6.2 % of cases, against 4.6 % in the middle of the range, with a
mean return of -3.7 %. On train the ordering was reversed (3.6 % against 4.8 %).

Findings from reviewing the diff, by severity:

1. **Critical, existing:** the fill model creates the profits (section 2.4). It makes the
   test comparison uninformative about real trading.
2. **High:** no incremental information (section 2.2).
3. **High, non-stationarity:** risk at the top of the range changes sign between train and
   validation. The feature's mean also shifts, from -0.25 to -0.33.
4. **Medium, hindsight in the sample:** markets were chosen by lifetime volume, trades and
   bar count, and `end_date` comes from a later snapshot. Both arms share this.
5. **Medium, collinearity:** rank correlation on train is 0.64 with the 32-bar channel, 0.55
   with price, 0.54 with the 32-bar return and 0.39 with `rsi`.
6. **Medium, incomplete window:** 32 % of decision bars have less than 7 days of history,
   so the feature then measures the range since listing.
7. **Medium, cost:** training ran at about 175 steps/s against 960. The environment rebuilds
   the full history on every step for any extra feature.
8. **Low:** 0 means both "warm-up" and "mid-range". The network cannot tell them apart.
9. **Low, dimensionality:** 32 more inputs, slow-moving and so nearly constant in a window.

## 4. Next steps

1. **Fix the fill model first.** Refuse fills in bars without trades, and charge a spread of
   at least one tick in price units, not basis points. Then retrain the baseline. A policy
   that buys at random should lose money in the fixed simulator.
2. **Then repeat this A/B unchanged.** Use a new test period (2025-10 onwards), because this
   one has now been used. Expect a null result, given section 2.2.
3. **Use the real data from now on**, with `--mask-clock`, and decide whether masking should
   be the default. It changes what old checkpoints mean, so that is the owner's call.
4. **Cache features per episode** to recover the fivefold slowdown.

## Reproduce

```
curl -L -o markets.parquet https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data/resolve/v2026-12-14/2026-12-14/markets.parquet
python scripts/build_real_sample_20261222.py --markets markets.parquet --out data/real
./scripts/run_ab_20261222_channel.sh
python scripts/channel_ic_20261222.py --out ic.json
python scripts/channel_risk_20261222.py --out risk.json
python scripts/channel_eval_20261222.py --split test --out test.json
python scripts/channel_fill_audit_20261222.py --out fill_audit.json
```

Raw results and the plan: `docs/daily_plans/results_20261222_channel/`,
`docs/daily_plans/plan_20261222_channel.md`.
