# Debugging attempts (VALIDATION)
## Attempt 1 of 3
- Error: `RuntimeError: market '2334279' has 30 bars, need >= 33` in HistoricalFeed.reset, during base_s0/s1/s2.
- Cause: the sampler kept whole hours up to the scheduled end, so trades after an end on the hour counted as a bar
  (8 dev and 15 test A/B markets; the gate pool had such rows too).
- Change: hourly bars of the drawn markets now stop at the scheduled end, like `build_bars`. Runs deleted, gate rerun.
- Outcome: no A/B market under 33 bars. Entry hour, entry price and decision price equal `build_bars` in all 2,209 markets.
- Aside: the first rebuild failed on HTTP 429, because it read the remote footer although all files were cached. A
  complete cache now needs no network. No trading logic was involved.
