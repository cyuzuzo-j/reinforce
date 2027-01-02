# Debugging log, 2027-01-02 (combo_demand)

## Attempt 1
- **Error:** in the first gate, 24-hour "pre-match" price moves had a standard deviation of 0.18 to 0.23, far too much for prices before a match.
- **Suspected cause:** for esports, `end_date` lies after the match, not at its start. 99 to 100 % of the lol, cs2, val and
  dota2 markets in the dev sample had a last price within 5 cents of 0 or 1. The plan's target assumes that bars stop at the start.
- **Change:** the sampler drops league codes in which over half of the dev markets were decided at `end_date`. The plan was amended.
- **Outcome:** fixed. The standard deviation of the 24-hour move fell to 0.046 on train and 0.056 on validation. The gate verdict did not change.
