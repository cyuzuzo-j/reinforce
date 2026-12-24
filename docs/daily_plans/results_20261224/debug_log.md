# Debug log, 2026-12-24
## Attempt 1
- Error: `duckdb InvalidInputException: No magic bytes found at end of file data/dev/quant_sample.parquet`
  in cand_s3, at an env reset, minutes into training.
- Cause: operator error. A rebuild of data/dev (delayed by Hugging Face rate limits) was still
  running and overwrote the file while training read it.
- Change: none to code. Stopped and deleted all partial runs, confirmed the rebuilt sample equals the
  earlier one row for row, restarted all 10 runs with nothing writing to data/dev.
