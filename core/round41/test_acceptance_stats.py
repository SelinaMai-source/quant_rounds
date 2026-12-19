"""Synthetic release-boundary, fixed-dispersion, pairing and gate tests."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from core.round41 import acceptance_stats as m


def test_only_locked_survivor():
    gate = json.dumps({"eligible": [m.TEST]}).encode()
    lock = {
        "allowed": list(m.ALLOWED),
        "development_gate_sha256": m.digest(gate),
        "development_daily_sr_std": 0.003,
    }
    assert m.authorize(lock, gate) == 0.003
    with pytest.raises(ValueError, match="gate changed"):
        m.authorize(lock, gate + b" ")
    with pytest.raises(ValueError, match="one locked design"):
        m.authorize({**lock, "allowed": [m.REF, m.TEST, "X"]}, gate)
    with pytest.raises(ValueError, match="dispersion"):
        m.authorize({**lock, "development_daily_sr_std": np.nan}, gate)
    bad = json.dumps({"eligible": []}).encode()
    with pytest.raises(ValueError, match="Unapproved"):
        m.authorize({**lock, "development_gate_sha256": m.digest(bad)}, bad)


def test_only_authorized_unique_receipts_before_loading():
    receipt = [
        {
            "code": c,
            "scenario": s,
            "terminal_positions": 0,
            "accounting_verified": True,
            "last_nav": str(m.END.date()),
            "last_exit": str(m.END.date()),
            "sell_tax_bps": 5,
            "extra_bps": {"S1": 10, "S2": 20}.get(s, 0),
            "orders_sha256": "a" * 64,
        }
        for c in m.ALLOWED
        for s in m.SCENARIOS
    ]
    assert len(m.verify_records(receipt)) == 12
    for bad in (receipt[:-1], receipt + [receipt[1]], receipt + [{**receipt[0], "code": "X"}]):
        with pytest.raises(ValueError, match="receipt"):
            m.verify_records(bad)
    receipt[2]["orders_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="Slippage"):
        m.verify_records(receipt)


def test_frozen_dispersion_not_estimated_from_survivor():
    x = np.random.default_rng(10).normal(0.0003, 0.01, 400)
    result = m.dsr(x, 0.0034)
    assert result["deflation_std_5"] == 0.0034
    assert result["deflation_std_188"] == pytest.approx(1 / np.sqrt(399))
    assert result["daily_sr"] == pytest.approx(x.mean() / x.std(ddof=1))
    assert result["dsr_188"] <= result["dsr_5"]
    with pytest.raises(ValueError):
        m.dsr(np.zeros(50), 0.01)


def test_gate_strict_directions_and_inclusive_bounds():
    rows = [
        {
            "code": m.TEST,
            "scenario": s,
            "period": period,
            "delta_sharpe": 0.05,
            "delta_cagr": 0.01,
            "delta_max_drawdown": -0.02,
            "nav_relative_gain": 0.01,
            "delta_outside_gain": 0.01,
            "dsr_5": 0.95,
            "dsr_188": 0.2,
        }
        for s in m.SCENARIOS
        for period in m.PERIODS
    ]
    metrics = pd.DataFrame(rows)
    assert m.verdict(metrics)["ready_for_review"] == [m.TEST]
    metrics.loc[metrics.period.eq("holdout"), "delta_cagr"] = 0.0
    metrics.loc[metrics.scenario.eq("S5"), "delta_max_drawdown"] = -0.02001
    metrics.loc[metrics.scenario.eq("S0"), "delta_outside_gain"] = 0.0
    metrics["dsr_5"] = 0.94
    report = m.verdict(metrics)
    assert set(report["failed"]) == {"economic", "stress", "holdout", "dsr"}
    assert report["failed_economic"] == ["outside"]
    assert report["failed_stress"] == ["S5"]
    assert not report["AUTO_PROMOTE"] and not report["ready_for_review"]


def test_segment_continuity_and_scenario_specific_comparison():
    dates = pd.bdate_range(m.START, m.END)
    r = np.random.default_rng(8).normal(0.0003, 0.01, len(dates))
    realized = pd.Series(r[3::5], index=dates[3::5])
    books = {}
    for j, s in enumerate(m.SCENARIOS):
        for c in m.ALLOWED:
            x = r.copy() + 0.0001 * j
            if c == m.TEST and s == "S0":
                x[dates.year > 2023] += 0.0001
            x[0] = 0
            books[c, s] = pd.Series((1 + x).cumprod() * 300000.0, index=dates), realized
    tables = m.compare(books, 0.005)
    rows = tables["acceptance_metrics"].set_index(["code", "scenario", "period"])
    assert len(rows) == 36 and len(tables["acceptance_yearly"]) == 108
    assert rows.at[(m.TEST, "S0", "dev"), "delta_sharpe"] == 0
    assert rows.at[(m.TEST, "S0", "holdout"), "delta_sharpe"] > 0
    assert rows.at[(m.TEST, "S4", "full"), "delta_sharpe"] == 0
    for c in m.ALLOWED:
        dev, hold, full = [rows.loc[c, "S0", p] for p in ("dev", "holdout", "full")]
        assert dev.nav_end == hold.nav_start
        assert dev.completed_trades + hold.completed_trades == full.completed_trades
        assert (1 + dev.total_return) * (1 + hold.total_return) == pytest.approx(
            1 + full.total_return
        )
    pair = tables["acceptance_paired"]
    assert (
        len(pair) == 6 and pair.sharpe_delta_valid.eq(5000).all() and pair.seed.eq(41017).all()
    )
