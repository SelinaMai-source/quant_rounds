"""Synthetic-only independent gate, comparative statistics and control checks."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kurtosis, norm, skew

from core.round43 import acceptance as a


def _books(both=True):
    start, end = a.PERIODS["full"]
    days = pd.bdate_range(start, end, freq="4B")
    rng = np.random.default_rng(71)
    result = {}
    codes = [a.REF, a.B1] + ([a.B2] if both else [])
    for code in codes:
        r = rng.normal(0.002, 0.005, len(days))
        r[0] = 0.0
        exits = pd.Series(np.sin(np.arange(1, len(days))) * 0.03, index=days[1:])
        for scenario in a.SCENARIOS if code == a.REF else (*a.SCENARIOS, *a.CONTROLS):
            daily = r.copy()
            observed = exits
            if scenario == "ALLNAN":
                daily[:] = 0.0
                observed = exits.iloc[:0]
            elif scenario == "SHUFFLE":
                daily[1:] = r[:0:-1]
            elif scenario == "FUTURE":
                daily[days > a.CUT] *= -1
            elif scenario != "S0":
                daily[1:] -= int(scenario[1:]) * 0.00003
            nav = pd.Series(a.INITIAL * np.cumprod(1.0 + daily), index=days)
            result[code, scenario] = nav, observed
    return result


def test_no_account_opened_when_ineligible(monkeypatch):
    monkeypatch.setattr(a, "_load", lambda *_: pytest.fail("An account was opened"))
    for bad in [[], [a.B1, a.B1], [a.REF], ["unsupported"]]:
        with pytest.raises(ValueError, match="admitted"):
            a.run(Path("unused"), bad)
    assert a._eligible([a.B2]) == [a.B2]
    assert a._eligible([a.B2, a.B1]) == [a.B1, a.B2]


def test_independent_threshold_rechecked_and_unadmitted_book_never_opened(monkeypatch):
    books = _books()
    seen = []

    def reader(folder, dates, cash):
        key = folder.parent.name, folder.name
        seen.append(key)
        assert cash == (folder.name == "ALLNAN")
        return books[key]

    monkeypatch.setattr(a.prior, "_read", reader)
    loaded = a._load(Path("unused"), [a.B2])
    assert not any(code == a.B1 for code, _ in seen)
    assert set(seen) == set(loaded)
    nav, _ = books[a.B2, "S0"]
    nav.iloc[1:] = a.INITIAL * np.exp(-np.arange(1, len(nav)) * 0.0003)
    with pytest.raises(ValueError, match="Independent gate"):
        a._load(Path("unused"), [a.B2])


def test_dsr_nine_and_identical_development_paths():
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0.001, 0.01, 310))
    daily = {(a.B1, "S0", "dev"): r, (a.B2, "S0", "dev"): r.copy(), (a.B1, "S4", "dev"): r * 2}
    dispersion, codes = a._dispersion(daily)
    assert dispersion == 0 and codes == [a.B1]
    stat = a.dsr(r, dispersion)
    sr = r.mean() / r.std(ddof=1)
    se = math.sqrt(
        (
            1.0
            - sr * skew(r, bias=False)
            + (kurtosis(r, bias=False, fisher=False) - 1) * sr**2 / 4
        )
        / (len(r) - 1)
    )
    bench = (
        (1.0 - np.euler_gamma) * norm.ppf(1 - 1 / 9)
        + np.euler_gamma * norm.ppf(1 - 1 / (9 * np.e))
    ) / np.sqrt(len(r) - 1)
    assert stat["dsr_9"] == pytest.approx(norm.cdf((sr - bench) / se))
    assert not any("246" in name for name in stat)


def test_monthly_cash_friction_and_control_guards():
    books = _books(False)
    ledger = a._mix(books, a.B1)
    rows = a._controls(books, [a.B1, *a.PAIRS])
    for code, (cash, w) in a.PAIRS.items():
        assert rows[code]["allnan_matches"] == cash
        assert books[code, "ALLNAN"][0].equals(books[cash, "S0"][0])
        assert not books[code, "S3"][0].equals(books[code, "S0"][0])
        for leg in (code, cash):
            logs = [x for x in ledger if x["code"] == leg and x["scenario"] == "S0"]
            assert logs[0]["fee"] == 0 and logs[0]["target_weight_a"] == w
            assert all(r["transfer"] * 0.001 == r["fee"] for r in logs)
            assert sum(r["fee"] for r in logs) > 0.0
    books[a.B1, "FUTURE"][0].iloc[10] += 1.0
    with pytest.raises(AssertionError):
        a._controls(books, [a.B1])
    books[a.B1, "FUTURE"] = books[a.B1, "S0"]
    with pytest.raises(ValueError, match="Ineffective"):
        a._controls(books, [a.B1])


def test_same_weight_cash_gate_cannot_be_bypassed_by_absolute_dsr():
    code = next(iter(a.PAIRS))
    metrics = {
        "delta_sharpe": 0.05,
        "delta_cagr": 0.01,
        "nav_relative_gain": 0.01,
        "delta_max_drawdown": -0.02,
        "delta_outside_gain": 0.01,
        "dsr_9": 0.95,
        "cash_delta_sharpe": 0.01,
        "cash_delta_cagr": 0.01,
    }
    rows = {(code, s, p): dict(metrics) for s in a.SCENARIOS for p in a.PERIODS}
    assert a.verdict(code, rows)["status"] == "PASS"
    rows[code, "S0", "holdout"]["cash_delta_sharpe"] = 0.0
    rows[code, "S4", "full"]["cash_delta_cagr"] = -0.001
    outcome = a.verdict(code, rows)
    assert outcome["failed"] == ["cash"]
    assert set(outcome["failed_cash"]) == {"S4", "holdout"}
    rows[code, "S0", "full"]["dsr_9"] = 0.949
    assert "dsr" in a.verdict(code, rows)["failed"]


def test_complete_synthetic_acceptance(monkeypatch):
    saved = {}
    monkeypatch.setattr(a, "_load", lambda *_: _books())

    def capture(_, result, tables):
        json.dumps(result, allow_nan=False)
        saved.update(tables)

    monkeypatch.setattr(a, "_save", capture)
    result = a.run(Path("synthetic"), [a.B2, a.B1])
    assert result["trials"] == 9 and result["selected"] == a.B1
    assert len(result["designs"]) == 7
    assert len(saved["paired"]) == len(a.SCENARIOS) * 3 * 9
    assert all(
        r["draws"] == 5000 and r["block"] == 20 and r["seed"] == 43017 for r in saved["paired"]
    )
    for code, (cash, _) in a.PAIRS.items():
        design = result["designs"][code]
        assert len(design["paired"]) == 6
        assert design["full"]["cash_benchmark"] == cash
        assert design["controls"]["ALLNAN"]["cash_delta_sharpe"] == pytest.approx(0.0)
        assert design["full"]["n_obs"] == design["dev"]["n_obs"] + design["holdout"]["n_obs"]
        for period in a.PERIODS:
            contrasts = {
                r["benchmark"]: r["sharpe_delta"]
                for r in design["paired"]
                if r["period"] == period
            }
            assert contrasts[cash] == pytest.approx(design[period]["cash_delta_sharpe"])
            assert contrasts[a.REF] == pytest.approx(design[period]["delta_sharpe"])
        assert all("cash_win" in r for r in saved["annual"] if r["code"] == code)
