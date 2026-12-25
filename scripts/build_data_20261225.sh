#!/usr/bin/env bash
# Data for the taker_size_skew A/B. Usage: PYTHONPATH=. scripts/build_data_20261225.sh
# A larger pool costs no extra download: the same row groups are read and filtered.
set -euo pipefail
python scripts/build_sample.py --n-markets 1500 --pool 20000 --start 2025-06-01 \
  --end 2026-03-31 --max-days 45 --out data/dev &
dev=$!
python scripts/build_sample.py --n-markets 400 --pool 65000 --start 2026-09-08 \
  --end 2026-12-15 --max-days 45 --out data/test
wait "$dev"
