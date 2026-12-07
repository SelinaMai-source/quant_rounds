from pathlib import Path
import sys

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
PROJECT = REPO.parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO), str(PROJECT / "CoAlpha/src")]

from core.round34_r7_v1.research import apply_timing
from core.round34_r7_v1.baseline import require_parity


def test_original_risk_and_frozen_ranking():
    date = pd.date_range("2020-01-01", periods=3)
    alpha = pd.DataFrame({"signal_date": date.repeat(2), "instrument_id": ["A", "B"] * 3,
                          "score": [.8, .5] * 3})
    risk = pd.DataFrame({"signal_date": date, "allocation_multiplier": [0., 1., .5]})
    values = pd.DataFrame({"date": date, "value": [2., 2., 0.]})
    one = apply_timing(alpha, risk, values, {"direction": 1, "threshold": 1, "timing": "T1"})
    two = apply_timing(alpha, risk, values, {"direction": 1, "threshold": 1, "timing": "T2"})
    assert one.signal_date.min() == date[1]
    assert one.allocation_multiplier.to_list() == [.5, .5, .5, .5]
    assert two.allocation_multiplier.to_list() == [.25, .25, 1., 1., .5, .5]
    assert two.score.to_list() == alpha.score.to_list()


def test_real_e0_ledger_parity():
    location = PROJECT / "result/round34_r7_v1"
    if not (location / "audit/e0_parity.json").exists():
        pytest.skip("Requires the server replay")
    proof = require_parity(location)
    assert [list(x.values())[0]["terminal_nav"] for x in proof.values()] == pytest.approx(
        [7761997.913459034, 300057.5270877236])
    assert all(item["ledger_types"] == 10 for stage in proof.values() for item in stage.values())
