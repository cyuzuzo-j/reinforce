"""Test for the payoff clean-up of the event sampler."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from build_event_sample_20261227 import settle


def test_settle_snaps_only_closed_markets_within_a_cent():
    raw = pd.Series(["['0.0005', '0.9995']", "['0.9955', '0.0045']", "['0', '1']",
                     "['1', '0']", "['0.5', '0.5']", "['0.0005', '0.9995']"])
    closed = pd.Series([1, 1, 1, 1, 1, 0])
    want = ["[0, 1]", "[1, 0]", "[0, 1]", "[1, 0]", raw[4], raw[5]]
    assert settle(raw, closed).tolist() == want
