"""Synthetic unit tests. No accounts or market data are accessed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.round40 import stats


def test_reset_before_first_return_and_drift_between():
    d = pd.to_datetime(["2023-12-27", "2023-12-28", "2023-12-29", "2024-01-02", "2024-01-03"])
    a = pd.Series([300000.0, 330000.0, 363000.0, 326700.0, 326700.0], index=d)
    b = pd.Series([300000.0, 300000.0, 300000.0, 300000.0, 330000.0], index=d)
    result, log = stats.capital_mix(a, b, 0.8)
    dec = 300000.0 * (0.8 * 1.21 + 0.2)
    np.testing.assert_allclose(
        result,
        [300000.0, 324000.0, dec, dec * (0.8 * 0.9 + 0.2), dec * (0.8 * 0.9 + 0.2 * 1.1)],
    )
    assert len(log) == 2 and log[1]["reset_date"] == "2024-01-02"
    assert log[1]["prior_weight_a"] == pytest.approx(0.8 * 363000.0 / dec)


def test_same_account_replicates_and_missing_marks_rejected():
    d = pd.bdate_range("2024-01-01", periods=53)
    x = pd.Series(np.linspace(300000.0, 400000.0, 53), index=d)
    same, _ = stats.capital_mix(x, x, 0.7)
    np.testing.assert_array_equal(same, x)
    for bad in (
        x.iloc[:-1],
        x.iloc[::-1],
        x.mask(x.index == d[-1]),
        x.replace(x.iloc[-1], 0.0),
    ):
        with pytest.raises(ValueError):
            stats.capital_mix(x, bad, 0.7)


def test_holdout_includes_first_return_and_counts_each_leg_by_exit():
    d = pd.to_datetime(["2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04"])
    nav = pd.Series([300000.0, 330000.0, 330000.0, 297000.0], index=d)
    trades = pd.Series([0.1, -0.1, 0.0, 0.1], index=[d[0], d[1], d[1], d[2]])
    result, r = stats.describe(nav, trades, "2024-01-01", "2024-01-04")
    np.testing.assert_allclose(r, [0.1, 0.0, -0.1])
    assert result["completed_trades"] == 3 and result["trade_win_rate"] == pytest.approx(1 / 3)
    assert result["max_drawdown"] == pytest.approx(-0.1)
    assert result["nav_start"] == 300000.0


@pytest.mark.parametrize("n", [120, 123])
def test_rolling_sum_bootstrap_matches_literal_indices(n):
    rng = np.random.default_rng(10)
    dates = pd.bdate_range("2018-01-02", periods=n)
    x = rng.normal(size=(n, 2))
    frame = pd.DataFrame(x, index=dates, columns=[stats.REF, "X"])
    rows = stats.paired(frame, block=20, draws=315, seed=4)
    assert rows[0]["sharpe_delta_low"] == rows[0]["sharpe_delta_high"] == 0
    starts = np.random.default_rng(4).integers(0, n, (315, (n + 19) // 20, 1))
    idx = ((starts + np.arange(20)) % n).reshape(315, -1)[:, :n]
    sr = x[idx].mean(axis=1) / x[idx].std(axis=1, ddof=1) * np.sqrt(252)
    lo, hi = np.quantile(sr[:, 1] - sr[:, 0], [0.025, 0.975])
    assert rows[1]["sharpe_delta_low"] == pytest.approx(lo, abs=1e-11)
    assert rows[1]["sharpe_delta_high"] == pytest.approx(hi, abs=1e-11)


def test_dsr_daily_spread_and_incomplete_panel():
    x = np.random.default_rng(2).normal(size=(200, 8))
    frame = pd.DataFrame(x, columns=stats.CODES)
    results = stats.deflation(frame)
    assert len(results) == 8
    daily_ratio = x.mean(axis=0) / x.std(axis=0, ddof=1)
    assert results[0]["cross_design_variance"] == pytest.approx(daily_ratio.var(ddof=1))
    assert all(r["dsr_188"] <= r["dsr_8"] for r in results)
    with pytest.raises(ValueError):
        stats.deflation(frame.iloc[:, 1:])
    frame.iloc[1, 0] = np.nan
    with pytest.raises(ValueError):
        stats.deflation(frame)


def test_conjunctive_gates_and_diagnostic_ineligible():
    rows = []
    for code in stats.CODES:
        for scenario in stats.SCENARIOS:
            for period in stats.PERIODS:
                rows.append(
                    {
                        "code": code,
                        "scenario": scenario,
                        "period": period,
                        "delta_cagr": 0.01,
                        "delta_sharpe": 0.05,
                        "delta_max_drawdown": -0.02,
                        "delta_outside_gain": 0.0001,
                        "nav_relative_gain": 0.01,
                    }
                )
    metrics = pd.DataFrame(rows)
    dsr = pd.DataFrame({"code": stats.CODES, "period": "full", "dsr_8": 0.95})
    passing = stats.passes(metrics, dsr).set_index("code")
    assert passing.at[stats.REF, "status"] == "REFERENCE"
    assert not passing.at[stats.SLEEVE, "eligible_for_review"]
    assert passing.at["P1_W05", "status"] == "PASS"
    metrics.loc[metrics.scenario == "S5", "delta_max_drawdown"] = -0.021
    metrics.loc[metrics.scenario == "S0", "delta_outside_gain"] = 0
    metrics.loc[metrics.period == "holdout", "delta_cagr"] = 0
    dsr["dsr_8"] = 0.949
    failed = stats.passes(metrics, dsr).set_index("code")
    x = failed.loc["P1_W05"]
    assert x.failed == "economic|holdout|stress|dsr"
    assert x.failed_stress == "S5" and x.failed_economic == "outside"


def test_aggregate_distinct_scenarios_and_both_sleeves(monkeypatch):
    dates = pd.bdate_range("2023-07-01", "2024-06-28")
    monkeypatch.setattr(
        stats,
        "PERIODS",
        {
            "full": ("2023-07-01", "2024-06-28"),
            "dev": ("2023-07-01", "2023-12-29"),
            "holdout": ("2024-01-01", "2024-06-28"),
        },
    )
    rng = np.random.default_rng(16)
    books = {}
    for scenario in stats.SCENARIOS:
        for code in stats.NATIVE:
            r = rng.normal(0.0004, 0.01, len(dates))
            r[0] = 0
            nav = pd.Series(300000.0 * (1 + r).cumprod(), index=dates)
            trades = pd.Series(r[4::5], index=dates[4::5])
            books[code, scenario] = (nav, trades)
    frames = stats.comparison(books)
    metrics = frames["metrics"].set_index(["code", "scenario", "period"])
    assert len(metrics) == 144 and len(frames["sleeve_correlation"]) == 18
    assert len(frames["paired_bootstrap"]) == len(frames["deflated_sharpe"]) == 24
    for code, wa in stats.MIXES.items():
        for scenario in stats.SCENARIOS:
            a, b = [books[key, scenario][0] for key in (stats.REF, stats.SLEEVE)]
            end = stats.capital_mix(a, b, wa)[0].iloc[-1]
            assert metrics.at[(code, scenario, "full"), "nav_end"] == pytest.approx(end)
            assert metrics.at[(code, scenario, "full"), "completed_trades"] == 2 * len(
                dates[4::5]
            )
