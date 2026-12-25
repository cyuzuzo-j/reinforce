# Plan, 2026-12-25: `taker_size_skew`

## 0. What has been tried

`main` registers over 30 features, all built from price and volume: log-odds momentum,
velocity, VWAP gaps, RSI/MACD, tick-rule flow, Chaikin flow, Amihud, volume surprise,
range/close variance. Unmerged branches add a variance clock, a 7-day channel, a
path-consistency ratio and `taker_imbalance` (true taker side, 24 bars). No evaluation
recommended merging one into the defaults. The last three real-data runs failed their
validation IC gate.

No feature so far uses trade **counts** or trade **size**. That is what this run tests.

Two lessons from earlier reports are applied: targets are also checked after removing the
bid-ask bounce, and the A/B is preceded by a baseline-only pilot (section 3), because
4 of 5 baselines made no trade in the last run.

## 1. Formula

All terms are 1h bars of one market. Row t uses trades in bars t-23 .. t only.

    T_t = sum_24(tokens bought by takers - tokens sold by takers) / sum_24(tokens traded)
    C_t = sum_24(taker buy trades - taker sell trades)            / sum_24(trades)
    out_t = (T_t - C_t) * n / (n + 10),   n = sum_24(trades),  0 when n = 0

- T weights every trade by size and C weights them equally, so the gap is the covariance
  of direction and relative size. Positive: the large tickets are on the buy side.
- It is exactly 0 if all trades have the same size, or if all have the same direction.
  0 therefore correctly means "no evidence that size takes a side", also in warm-up.
- 24 bars is one daily cycle. 10 trades is a prior against thin windows. Neither will be
  changed after seeing results.

## 2. Expected edge

Hypothesis: **positive** relation with later returns. Large tickets come from traders with
more capital and research, small ones from retail buyers. `taker_imbalance` adds the two
together, which may be why it showed nothing. If large takers are better informed and the
price adjusts slowly, their side should keep winning. The other side is the small taker,
and makers who quote by price and not by counterparty. It could persist because books are
thin, so large traders spread their orders over hours.

Rival explanations: large tickets are hedges, exits or wash trades (zero or negative), or
makers already adjust to size (zero).

**Known weakness.** One large order that hits several makers appears as several fills, so
its size is understated and its count overstated. That biases the feature toward 0.

## 3. Validation

**Data.** SII-WANGZJ/Polymarket_data release 2026-12-23, `scripts/build_data_20261225.sh`:
random resolved markets, scheduled life 7 to 45 days, activity checked in the first 32
hours only.

| Split | Created from | Scheduled end by | Markets (at most) |
|---|---|---|---|
| Dev: train + validation | 2025-06-01 | 2026-03-31 | 1500 |
| Test, scored once | 2026-09-08 | 2026-12-15 | 400 |

`chronological_split` (`--eval-frac 0.2`) separates train from validation and purges
markets that overlap in time. The gap before test is over 5 months. The dev period was
used by the last run (a smaller random sample). The test period is unused.

**Both arms** use the leak fix, a 1 cent half-spread plus 10 bps per fill, and no fills in
bars without trades, as in the last two runs.

**Pilot, baseline only, validation only, before any candidate is trained.** Seeds 0 to 2,
120,000 steps, existing flags only:
- A: settings of the last run (`--ent-coef 0.01`).
- B: `--ent-coef 0.05`.
- C: `--half-spread 0` during training. Scoring always charges the full costs.

Choose the setting with the most seeds that trade in at least 20 % of validation markets.
Ties go to the earlier letter. Returns are not used to choose.

**A/B.** `scripts/train.py`, seeds 0 to 4, 120,000 steps, 4 envs, `--n-steps 1024`,
`--initial-cash 1`, chosen setting in both arms. The arms differ only by
`--extra-features taker_size_skew`. The final model is scored.

**Metrics**
- Validation rank IC with `close_{t+24} - open_{t+1}`. The partial IC controls for price,
  1/8/32/168-bar log-odds returns, tick-rule flow and the 24-bar taker imbalance T_t with
  its original prior of 200 tokens.
- The same on bounce-adjusted prices (method of 2026-12-24, diagnostic only).
- Test, once: mean return per market, Sharpe across markets, annualised Sharpe of the
  equal-weight daily portfolio. Intervals are 95 % and resample whole events.

## 4. Rejection rule (fixed before training)

Reject for the default observation set if **any** holds:
1. Validation partial IC at 24 bars is not positive with its interval above 0, on raw
   **and** on bounce-adjusted prices.
2. The test difference in mean return (candidate minus baseline, seeds averaged) has an
   interval that includes 0 or lies below it.
3. The candidate's cross-market Sharpe beats the baseline's in fewer than 4 of 5 seeds.

If fewer than 3 of 5 baseline seeds trade in at least 20 % of test markets, the A/B is
also reported as uninformative. Training runs whatever rule 1 says.
