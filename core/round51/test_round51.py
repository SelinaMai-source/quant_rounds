"""Development clock, source integrity, paired ranking, and admission tests."""

import numpy as np
import pandas as pd
import pytest
import study51 as s
from book51 import jobs_for
from import51 import project
from lock51 import compare
from daily51 import history


def test_no_daily_lookahead_or_cross_stock():
    days = pd.bdate_range("2022-01-05", periods=61)
    raw = pd.DataFrame(
        dict(
            instrument_id="a",
            trade_date=days,
            close=9.0,
            pre_close=10.0,
            amount=10.0,
            turnover_rate=1.0,
        )
    )
    raw.loc[60, ["amount", "turnover_rate", "close"]] = [1e5, 1e5, 1e5]
    z = history(
        raw,
        pd.DataFrame(
            dict(
                instrument_id=["a", "b", "a"], trade_date=[days[-1], days[-1], days[1]]
            )
        ),
    )
    np.testing.assert_allclose(z.loc[0, s.DAILY].astype(float), [0.01, 0.05, 1, 0.01])
    assert z.loc[1:, s.DAILY].isna().all().all()


def test_pass_requires_matching_three(monkeypatch, tmp_path):
    monkeypatch.setattr(s, "OUT", tmp_path)
    calls = []

    def f(dev, col, other):
        calls.append(other)
        assert dev.trade_date.min() == s.FIRST
        return {"mean_spearman": dict(F15=0.44999, F20=-0.45).get(other, 0.2)}

    monkeypatch.setattr(s, "daily", f)
    d = pd.DataFrame(
        dict(trade_date=[s.FIRST - pd.Timedelta(days=1), s.FIRST], new=[2.0, 3.0])
    )
    found = s.design(d, "new", ["new"])
    assert set(found) == {"A_new_P1", "A_new_P2"}
    assert calls == s.BASES["A"] + s.BASES["B"]


def test_read_only_cut_and_identity(tmp_path, monkeypatch):
    monkeypatch.setattr("import51.ROOT", tmp_path / "repo")
    p = tmp_path / "h.parquet"
    key = pd.DataFrame(
        dict(
            trade_date=[s.FIRST, s.END, s.END + pd.Timedelta(days=4)], instrument_id="a"
        )
    )
    table = key.rename(columns={"trade_date": "date"}).assign(value=[3.0, 4.0, 100.0])
    table.to_parquet(p, index=False)
    info = {"sha256": s.sha(p)}
    with pytest.raises(ValueError, match="read-only"):
        project(key, p, info, "h", s.FIRST)
    p.chmod(0o444)
    np.testing.assert_allclose(project(key, p, info, "h", s.FIRST), [3.0, 4.0, np.nan])
    with pytest.raises(ValueError, match="digest"):
        project(key, p, {"sha256": "0"}, "h", s.FIRST)
    p.chmod(0o600)
    pd.concat([table, table]).to_parquet(p, index=False)
    p.chmod(0o444)
    with pytest.raises(ValueError, match="duplicate"):
        project(key, p, {"sha256": s.sha(p)}, "h", s.FIRST)


def test_ensemble_and_schedules():
    z = np.array([[0.5, 1, 0.75, 0.75], [1, 0.5, 0.75, 0.75]] * 5)
    assert np.all(s.ensemble(z, np.array([0, 0, 1, 1])) == 0.75)
    a = jobs_for("A_BASE_P1")
    assert len(a) == 91 and len(set(a)) == 91 and a[-1][1:] == (3, 0)
    with pytest.raises(ValueError):
        s.ensemble(z[:-1], np.array([0, 0, 1, 1]))


def test_selection_and_clock():
    rows = []
    names = ["a", "b", "c", "d", "e", "f", "g", "h"]
    for mode in ["original", "ten"]:
        p = dict(
            scenario=mode,
            annual=0.25,
            sharpe=1.0,
            ex3=0.07,
            dd=-0.20,
            passed=1 if mode == "ten" else 65,
        )
        rows.append(dict(**p, code="A_BASE_P1"))
        for i, name in enumerate(names):
            v = dict(
                p,
                code="A_" + name + "_P1",
                annual=0.255,
                sharpe=1.1,
                ex3=0.08 + 0.01 * i,
                dd=-0.21,
            )
            if name == "a" and mode == "ten":
                v["passed"] = 0
            if name == "c" and mode == "original":
                v["ex3"] = p["ex3"]
            if name == "e" and mode == "ten":
                v["dd"] = -0.21001
            rows.append(v)
    results, ranks = compare(pd.DataFrame(rows), {k: k != "h" for k in names})
    assert ranks.loc[ranks.approved, "code"].tolist() == ["A_g_P1", "A_f_P1", "A_d_P1"]
    assert set(results.loc[~results.metric_pass, "failed"]) == {"passed", "dd", "ex3"}
    assert ranks.loc[ranks.code == "A_h_P1", "status"].item() == "TIMING_DIAGNOSTIC"
    assert ranks.eligible.sum() == 4


def test_orders_by_weaker_mode():
    rows = []
    for mode in ["original", "ten"]:
        for name in ["a", "b", "BASE"]:
            x = {"BASE": 0.02, "a": 0.3 if mode == "original" else 0.03, "b": 0.08}[
                name
            ]
            rows.append(
                dict(
                    scenario=mode,
                    code="B_" + name + "_P2",
                    annual=x,
                    sharpe=x,
                    ex3=x,
                    dd=-0.20,
                    passed=0,
                )
            )
    assert (
        compare(pd.DataFrame(rows), {"a": True, "b": True})[1].code.iloc[0] == "B_b_P2"
    )
