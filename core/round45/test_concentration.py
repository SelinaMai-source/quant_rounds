"""Synthetic cash paths only. No market data or account execution."""

import numpy as np
import pandas as pd
import pytest

from core.round45 import concentration as c


def _daily(dates, levels):
    assets = c.prior.INITIAL * np.asarray(levels, dtype=float)
    return pd.DataFrame(
        {
            "trade_date": dates,
            "total_asset": assets,
            "daily_return": assets / np.r_[c.prior.INITIAL, assets[:-1]] - 1.0,
            "trades": 0,
            "wins": 0,
        }
    )


def test_2025_carry_retains_first_day_and_reconciles_relative_terminal_wealth():
    dates = pd.to_datetime(["2024-12-30", "2024-12-31", "2025-01-02", "2025-01-03"])
    day = _daily(dates, [1.0, 2.0, 2.4, 2.5])
    ref = _daily(dates, [1.0, 1.5, 1.5, 1.55])
    logs = c._year_logs(day, dates, 2025) - c._year_logs(ref, dates, 2025)
    assert list(logs.index) == list(dates[2:])
    assert logs.iloc[0] == pytest.approx(np.log(1.2))
    assert logs.sum() == pytest.approx(np.log((2.5 / 2.0) / (1.55 / 1.5)))
    reset = _daily(dates[2:], [1.0, 1.1])
    with pytest.raises(ValueError, match="annual opening"):
        c._year_logs(reset, dates[2:], 2025)


def test_2026_reset_uses_all_valuation_days_and_rejects_calendar_mismatch():
    dates = pd.bdate_range("2026-01-05", periods=4)
    day = _daily(dates, [1.0, 1.05, 0.96, 1.01])
    logs = c._year_logs(day, dates, 2026)
    assert len(logs) == 4 and logs.iloc[0] == 0 and logs.sum() == pytest.approx(np.log(1.01))
    with pytest.raises(ValueError, match="calendars"):
        c._year_logs(day, dates + pd.Timedelta(days=1), 2026)
    day.loc[1, "daily_return"] = 0.50
    with pytest.raises(AssertionError):
        c._year_logs(day, dates, 2026)


def _matrix():
    return pd.DataFrame(
        {
            "a": [0.03, -0.04, 0.02, 0.01, 0.03, 0.0],
            "x": [0.09, 0.03, 0.01, -0.05, 0.02, 0.01],
            "y": [0.02, 0.05, 0.04, 0.01, -0.01, 0.0],
            "z": [-0.05, 0.06, 0.01, 0.02, -0.01, 0.0],
        },
        index=pd.bdate_range("2025-01-02", periods=6),
    )


def test_own_best_vs_matched_observed_dates_and_null_medians():
    matrix = _matrix()
    rows = c._summarize(2025, matrix, {"a": ["x", "y", "z"]})
    real, x, y, z = rows
    assert real["n"] == 6 and real["positive_days"] == 4 and real["negative_days"] == 1
    assert real["positive_log"] == pytest.approx(0.09) and real[
        "negative_log"
    ] == pytest.approx(-0.04)
    assert real["log_delta"] == pytest.approx(0.05)
    assert real["best_day"] == 0.03 and real["best_date"] == "2025-01-02"
    assert real["top3"] == pytest.approx(0.08) and real["top3_days"] == 3
    assert real["top3_dates"] == "2025-01-02|2025-01-08|2025-01-06"
    assert real["ex_best"] == pytest.approx(0.02)
    assert real["ex_top3"] == pytest.approx(-0.03)
    assert real["nulls_same_best"] == 1 and real["nulls_positive_on_best"] == 2
    assert real["null_median_on_best"] == 0.02 and real["n_null"] == 3
    assert x["is_null"] and not real["is_null"]
    assert y["ex_best"] == pytest.approx(y["log_delta"] - 0.05)
    assert y["ex_observed_best"] == pytest.approx(y["log_delta"] - 0.02)
    assert z["ex_observed_top3"] == pytest.approx(z["log_delta"] + 0.05)
    for col in ("log_delta", "ex_observed_best", "ex_observed_top3"):
        median = np.median([x[col], y[col], z[col]])
        assert real["null_median_" + col] == pytest.approx(median)
        assert real["minus_null_median_" + col] == pytest.approx(real[col] - median)


def test_absent_positive_days_never_remove_losses():
    matrix = _matrix()
    matrix["a"] = [0.0, -0.05, 1e-15, -0.03, -0.01, 0.0]
    matrix["x"] = [0.0, 0.0, 0.01, 0.0, -0.01, 0.0]
    real, x, *_ = c._summarize(2025, matrix, {"a": ["x", "y", "z"]})
    assert real["best_date"] == real["top3_dates"] == ""
    assert real["top3_days"] == real["nulls_same_best"] == 0
    assert real["best_day"] == real["top3"] == 0
    assert real["ex_best"] == real["ex_top3"] == real["log_delta"]
    assert real["roundoff_log"] == 1e-15
    assert x["top3_days"] == 1 and x["ex_top3"] == -0.01
    assert x["ex_observed_top3"] == x["log_delta"]


def test_partial_family_nonfinite_and_duplicate_days_are_rejected():
    data = _matrix()
    for bad in [data.drop(columns="x"), data.assign(a=np.nan), pd.concat([data, data])]:
        with pytest.raises(ValueError, match="unmatched"):
            c._summarize(2025, bad, {"a": ["x", "y", "z"]})


def test_run_only_writes_aggregate_table(monkeypatch):
    monkeypatch.setattr(c, "_receipts", lambda: object())

    def fake(year, _):
        return pd.DataFrame(
            {code: np.arange(6, dtype=float) / 1e3 for code in c.CODES if code != c.p.REF},
            index=pd.bdate_range(f"{year}-02-01", periods=6),
        )

    monkeypatch.setattr(c, "_deltas", fake)
    saved = []
    monkeypatch.setattr(c, "write_text", lambda path, text: saved.append((path.name, text)))
    result = c.run()
    assert len(result) == 146 and len(saved) == 1 and saved[0][0] == "concentration.csv"
    assert set(result.year) == {2025, 2026} and not result.duplicated(["year", "code"]).any()
    assert "instrument_id" not in saved[0][1]
