"""Synthetic inputs and a stubbed scheduler. No calls to the trading engine."""
from concurrent.futures import Future
from types import SimpleNamespace

import pandas as pd
import pytest

from core.round45 import accounts as a


def signals():
    return pd.DataFrame({
        "signal_date": pd.to_datetime(["2018-01-03"]*3 + ["2026-07-23"]),
        "instrument_id": ["c", "b", "a", "a"],
        "score": [.1, .7, .7, .8],
        "allocation_multiplier": [1., 1., 1., .25],
    })


def test_exact_tie_order_and_identity():
    raw = signals()
    dates = pd.DatetimeIndex(raw.signal_date.unique())
    x = a._plan(raw, dates)
    y = a._plan(raw.iloc[::-1], dates)
    assert x.instrument_id.tolist() == ["a", "b", "c", "a"]
    original = a._identity(x, "test", "frozen", "vintage")
    assert original == a._identity(y, "test", "frozen", "vintage")
    change = a._identity(y.assign(score=y.score / 2), "test", "frozen", "vintage")
    assert original["model_identity"] != change["model_identity"]
    assert original["risk_state_sha256"] == change["risk_state_sha256"]
    raised = a._identity(y.assign(allocation_multiplier=1.), "test", "frozen", "vintage")
    assert raised["risk_state_sha256"] != original["risk_state_sha256"]


def test_invalid_signal_frames():
    raw = signals()
    dates = pd.DatetimeIndex(raw.signal_date.unique()).append(pd.DatetimeIndex([a.CUT]))
    bad = [raw.assign(score=float("inf")), raw.assign(signal_date=a.CUT),
           raw.assign(allocation_multiplier=[.5, 1., 1., .25]),
           raw.assign(allocation_multiplier=0.), pd.concat([raw, raw]), raw.drop(columns="score")]
    for frame in bad:
        with pytest.raises(ValueError):
            a._plan(frame, dates)


def test_closed_task_set():
    valid = ("stage1", "S0", "x")
    plans = {"x": signals()}
    assert a._tasks(plans, [valid], 2) == [valid]
    for tasks in ([valid, valid], [("stage3", "S0", "x")], [("stage1", "S4", "x")],
                  [("stage1", "S0", "../x")], [("stage2", "S0", "z")]):
        with pytest.raises(ValueError):
            a._tasks(plans, tasks, 2)


def test_freeze_required_and_order_independent_batches(monkeypatch, tmp_path):
    plans = {"x": signals(), "y": signals()}
    tasks = [("stage2", "S0", "x"), ("stage1", "S3", "y"), ("reset_2018", "S0", "x")]
    monkeypatch.setattr(a, "OUT", tmp_path)
    with pytest.raises(ValueError, match="Freeze"):
        a.run(plans, tasks, 2)
    frozen = tmp_path / "frozen_manifest.json"
    frozen.write_text('{"registration":1}')
    monkeypatch.setattr(a.prior, "_check_sources", lambda: "vintage")
    dates = pd.bdate_range("2018-01-02", a.CUT)
    monkeypatch.setattr(a.prior, "_market", lambda _: SimpleNamespace(calendar=dates))
    seen = []

    class FakePool:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, fn, task):
            seen.append(task)
            future = Future()
            future.set_result({})
            return future

    monkeypatch.setattr(a, "ProcessPoolExecutor", FakePool)
    monkeypatch.setattr(a, "_verify", lambda task, row, root, domain, identity, calendar:
                        (task, domain, identity))
    complete = a.run(plans, tasks, 2)
    assert seen[0] == tasks[1]  # long series submitted first
    assert [entry[0] for entry in complete] == tasks
    assert complete[:1] == a.run(plans, tasks[:1], 1)
    frozen.write_text('{"registration":2}')
    assert complete[0][1] != a.run(plans, tasks[:1], 1)[0][1]


def test_drift_rejected_before_verification_or_export(tmp_path):
    with pytest.raises(ValueError, match="binding"):
        a._verify(("stage1", "S0", "x"), {"signal_sha256": "other"}, tmp_path,
                  "study", {"signal_sha256": "expected"}, pd.DatetimeIndex([]))
