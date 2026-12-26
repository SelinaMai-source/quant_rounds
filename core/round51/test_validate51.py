"""Synthetic-only unit checks. These tests never initialize account data or predictors."""

import numpy as np
import pandas as pd
import pytest

import validate51 as v


def test_paired_scope():
    child = "B_signal_P2"
    lock = dict(
        approved=[child],
        ranking=[dict(code=child, approved=True, eligible=True, clock=True)],
        validation=dict(window=["2024-01-01", "2026-07-24"]),
    )
    assert v.select(lock, {"approved": [child]}) == [v.ANCHOR, "B_BASE_P2", child]
    with pytest.raises(ValueError):
        v.select(lock, {"approved": []})
    with pytest.raises(ValueError):
        v.select(dict(lock, approved=[]), {"approved": []})
    lock["ranking"][0]["clock"] = False
    with pytest.raises(ValueError):
        v.select(lock, {"approved": [child]})


def test_resume_is_identical_only(tmp_path):
    path = tmp_path / "opened.json"
    a = dict(codes=["A"], panel="a")
    with pytest.raises(ValueError):
        v.resume_guard(path, True, a)
    v.resume_guard(path, False, a)
    with pytest.raises(ValueError):
        v.resume_guard(path, False, a)
    with pytest.raises(ValueError):
        v.resume_guard(path, True, dict(a, panel="b"))
    v.resume_guard(path, True, a)


def test_fold_entry_boundary():
    x = pd.DataFrame(
        {
            "instrument_id": list("abcdefghi"),
            "trade_date": pd.to_datetime(
                ["2016-01-04"] * 2 + ["2019-12-24"] * 4 + ["2020-04-02"] * 3
            ),
            v.EXIT: pd.to_datetime(
                ["2016-01-05"] * 2
                + ["2019-12-27"] * 2
                + ["2020-01-01", None]
                + ["2020-04-07"] * 3
            ),
            v.LABEL: [1.0] * 9,
        }
    )
    tr, te = v.split(x, 2020)
    assert tr.instrument_id.tolist() == ["c", "d"]
    assert te.instrument_id.tolist() == ["g", "h", "i"]


def test_averaging_and_endpoint_passes():
    daily = np.tile(np.array([0.5, 1.0, 0.75, 0.75]), (150, 1))
    got = v.combine(daily, np.array([1, 1, 2, 2]))
    np.testing.assert_array_equal(got, np.tile(daily[0], (4, 1)))
    with pytest.raises(ValueError):
        v.combine(daily[:140], np.array([1, 1, 2, 2]))
    history = []
    for i in range(90):
        history.append(
            dict(
                window="history",
                scenario="original",
                code=v.ANCHOR,
                **dict(v.REFERENCE, passed=True),
            )
        )
    frame = pd.DataFrame(history)
    assert v.anchor_audit(frame).matched.all()
    frame.loc[0, "passed"] = False
    with pytest.raises(ValueError):
        v.anchor_audit(frame)


def test_annual_summary_uses_same_window_parents():
    rows = []
    for name in ("extension", "history"):
        for code, val in (("A_BASE_P1", 0.20), ("A_new_P1", 0.23)):
            d = dict(
                code=code,
                window=name,
                scenario="ten",
                annual=val,
                sharpe=val * 4,
                dd=-0.1,
                trades=10,
                rejections=2,
            )
            if name == "history":
                d.update(ex1=0.03, ex2=0.02, ex3=0.01, passed=False)
            d.update(
                {
                    str(y): val
                    for y in range(v.WINDOWS[name][0].year, v.WINDOWS[name][1].year + 1)
                }
            )
            rows.append(d)
    result = v.summarize(pd.DataFrame(rows))
    assert result.loc[result.window == "extension", "passed"].isna().all()
    np.testing.assert_allclose(
        result.loc[result.code == "A_new_P1", "delta_annual"], 0.03
    )
    assert "23.00%" in v.render(result)
