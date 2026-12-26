"""Synthetic checks for clock, deterministic ranking, read-only inputs and hard gates."""

import json

import numpy as np
import pandas as pd
import pytest
from study50 import ensemble, gates, external, sha
from lock50 import compare


def test_midrank_ensemble_is_order_independent():
    dates = np.array([1, 1, 1, 2, 2, 2, 2, 2])
    v = np.array(
        [[1, 2 / 3, 1 / 3, 0.9, 0.9, 0.6, 0.4, 0.2], [1 / 3, 2 / 3, 1, 0.6, 1, 0.8, 0.4, 0.2]]
        * 5
    )
    s = ensemble(v, dates)
    assert s[0] == s[1] == s[2]
    assert np.array_equal(s, ensemble(v[::-1], dates))
    assert s[3] == 0.75
    with pytest.raises(ValueError):
        ensemble(v[:9], dates)


@pytest.mark.parametrize("problem", ["date", "hash", "keys", "shape", "mode", "good", "inside"])
def test_input(tmp_path, problem, monkeypatch):
    monkeypatch.setattr("study50.ROOT", tmp_path if problem == "inside" else tmp_path / "repo")
    p = tmp_path / "export"
    p.mkdir()
    f = p / "z.parquet"
    a = pd.DataFrame(
        dict(
            date=pd.to_datetime(["2023-02-01", "2023-02-02"]),
            instrument_id=["a", "a"],
            value=[1.0, np.nan],
        )
    )
    if problem == "date":
        a.loc[1, "date"] = pd.Timestamp("2024-01-01")
    if problem == "keys":
        a.loc[1, "date"] = a.loc[0, "date"]
    if problem == "shape":
        a["unwanted"] = 0
    a.to_parquet(f, index=False)
    m = p / "manifest.json"
    m.write_text(
        json.dumps(
            dict(
                factors=[
                    dict(
                        short_id="1234abcd",
                        file=f.name,
                        oriented=True,
                        sha256=sha(f) if problem != "hash" else "wrong",
                    )
                ]
            )
        )
    )
    f.chmod(0o444 if problem != "mode" else 0o644)
    m.chmod(0o444)
    p.chmod(0o555)
    try:
        if problem == "good":
            values, receipt = external(p)
            assert values["1234abcd"]["1234abcd"].isna().sum() == 1
            assert receipt["manifest"] == sha(m)
        else:
            with pytest.raises(ValueError):
                external(p)
    finally:
        p.chmod(0o700)


def test_full_admission_requires_two_panels_and_confirmation():
    parent = dict(annual=0.30, sharpe=1.0, ex3=0.1, dd=-0.20, passed=5)
    child = dict(annual=0.31, sharpe=1.02, ex3=0.11, dd=-0.21, passed=6)
    assert all(gates(child, parent).values())
    assert not gates(child | {"dd": -0.210001}, parent)["dd"]
    rows = []
    for style in ["original", "three", "ten"]:
        rows.append(dict(code="A_BASE_P1", scenario=style, **parent))
        for i in range(4):
            rows.append(
                dict(code=f"A_{i}_P1", scenario=style, **(child | {"ex3": 0.11 + i * 0.01}))
            )
    x = pd.DataFrame(rows)
    assert compare(x)[1] == ["A_3_P1", "A_2_P1", "A_1_P1"]
    x.loc[x.scenario == "three", "passed"] = 5
    assert compare(x)[1] == []
    y = pd.DataFrame(rows)
    y.loc[y.scenario == "ten", "annual"] = 0.30
    assert compare(y)[1] == []
