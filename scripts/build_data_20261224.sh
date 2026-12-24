#!/usr/bin/env bash
# About 0.6 % of 2026 candidates survive the filters, hence the large test pool.
# Data for the taker_imbalance A/B. Usage: PYTHONPATH=. scripts/build_data_20261224.sh
set -euo pipefail
python scripts/build_sample.py --n-markets 600 --pool 9000 --start 2025-06-01 \
  --end 2026-03-31 --max-days 45 --out data/dev
python scripts/build_sample.py --n-markets 400 --pool 65000 --start 2026-04-08 \
  --end 2026-08-31 --max-days 45 --out data/test
