"""Boundary, gate and paired-account tests. All examples use synthetic observations."""

from pathlib import Path
import os

os.environ.setdefault("TOP", str(Path(__file__).resolve().parents[2]))
from common import decision, eligible, group_metric, END, parquet
from admission import advance
from screen import daily
import pytest
import pandas as pd
import numpy as np


def test_all_conditions_and_drawdown_boundary():
    base = dict(annual=0.2, sharpe=1.0, dd=-0.25, ex3=0.05, pass90=20)
    good = dict(annual=0.21, sharpe=1.02, dd=-0.26, ex3=0.07, pass90=85)
    assert all(decision(good, base).values())
    for k, v in dict(annual=0.2, sharpe=1.0, dd=-0.26001, ex3=0.05, pass90=84).items():
        assert not all(decision(good | {k: v}, base).values())
    assert eligible(0.44999999) and not eligible(-0.45) and not eligible(float("nan"))


def test_admission_requires_a_different_dimension():
    rows = [
        dict(code="a", added="w", base="BASE_A", dimension="chip", eligible=True),
        dict(code="b", added="x", base="BASE_A", dimension="chip", eligible=True),
    ]
    plan = {"a": {"features": ["j", "k", "l", "w"]}}
    assert not advance(rows, plan, {})[0]
    rows.append(dict(code="c", added="y", base="BASE_A", dimension="industry", eligible=True))
    corr = {frozenset(("y", x)): 0.06 for x in "jklw"}
    out, _ = advance(rows, plan, corr)
    assert out["A_FIVE"]["features"] == list("jklwy")
    corr[frozenset("wy")] = -0.45
    assert not advance(rows, plan, corr)[0]


def test_trim_is_per_account():
    g = np.array([[0.1, 0.2, 0.3, 0.6, 0.4, -0.1], [0.2, 0.4, 0.3, 0.9, 0.2, 0.1]])
    nav = np.column_stack([np.ones(2), np.cumprod(1 + g, axis=1)])
    t = pd.to_datetime(["2018-01-02"] + [str(y) + "-12-29" for y in range(2018, 2024)])
    m = group_metric(nav * 300000, t)
    assert np.allclose(
        m.ex3, [(0.9 * 1.1 * 1.2) ** (1 / 3) - 1, (1.1 * 1.2 * 1.2) ** (1 / 3) - 1]
    )
    assert list(m.passed) == [False, True]


def test_cutoff(tmp_path):
    path = tmp_path / "tiny.parquet"
    pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2018-01-01", "2023-12-29", "2024-01-02"]),
            "instrument_id": ["a", "b", "c"],
        }
    ).to_parquet(path)
    assert parquet(path).trade_date.max() == END
    with pytest.raises(ValueError):
        parquet(path, end=pd.Timestamp("2024-01-02"))


def test_correlation_by_common_pair_and_date():
    frame = pd.DataFrame(
        {
            "trade_date": [1] * 4 + [2] * 3 + [3] * 2,
            "a": [1, 2, 3, 4, 4, 3, 2, 1, 2],
            "b": [3, np.nan, 2, 1, 4, 3, 2, 1, 2],
        }
    )
    r = daily(frame, "a", "b")
    assert r["days"] == 2 and r["mean_spearman"] == 0 and r["mean_abs_spearman"] == 1


def test_holm_multiple_comparisons():
    from verify import holm

    assert np.allclose(holm([0.1, 0.001, 0.02]), [0.1, 0.003, 0.04])


def test_frozen_lock_and_no_validation():
    from common import OUT, read, sha

    f = OUT / "development_lock.json"
    if not f.exists():
        pytest.skip("Run after development has been sealed")
    decision = read(f)
    assert len(decision["approved"]) <= 3
    assert decision["validation_opened"] is False
    assert all(sha(OUT / k) == v for k, v in decision["files"].items())
    assert all(
        (row["code"] in decision["approved"]) == (row["decision"] == "APPROVED_FOR_VALIDATION")
        for row in decision["candidates"]
    )
    for row in decision["candidates"]:
        if row["code"] in decision["approved"]:
            assert row["clock"] == "close" and row["pass90"] >= 85 and row["passed_metrics"]
    assert decision["accounts"] == 90 * (decision["phase1"] + decision["phase2"] + 4)
