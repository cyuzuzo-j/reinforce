# Debug log
- Not an attempt (no code change): --viz-every-n-episodes 0 crashes VisualizationCallback (n // 0). Passed 1000000 instead.
- Attempt 1 of 3. Error: partial IC is NaN in channel_ic_20261222.py. Cause: r32 is undefined on the
  first usable bar (index 31) of each market. Change: drop rows with an undefined control.
  Outcome: fixed, all ICs finite.
