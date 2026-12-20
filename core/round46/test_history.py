"""Synthetic checks for the read-only archive comparison."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from core.round46 import history as h


def test_raw_digest_and_footer_must_match_before_reading(monkeypatch):
    payload = b"simulated archived bytes"
    checksum = hashlib.sha256(payload).hexdigest()
    file = SimpleNamespace(
        read_bytes=lambda: payload, stat=lambda: SimpleNamespace(st_size=len(payload))
    )
    metadata = {"sha256": checksum, "bytes": len(payload), "rows": 3}
    monkeypatch.setattr(
        h.pq, "ParquetFile", lambda _: SimpleNamespace(metadata=SimpleNamespace(num_rows=3))
    )
    assert h._verified(file, metadata) == checksum
    for key, value in [("sha256", "bad"), ("bytes", 0), ("rows", 2)]:
        with pytest.raises(ValueError, match="Ledger"):
            h._verified(file, metadata | {key: value})


def test_cutoff_is_applied_at_read_and_nav_keeps_first_zero(monkeypatch):
    dates = pd.bdate_range(end=h.stats.END, periods=3)
    nav = np.array([300000.0, 360000.0, 324000.0])
    returns = nav / np.r_[300000.0, nav[:-1]] - 1
    frame = pd.DataFrame({"trade_date": dates, "total_asset": nav, "daily_return": returns})

    def read(path, columns, filters):
        assert path.name == "nav.parquet"
        assert columns == list(frame.columns)
        assert filters == [("trade_date", "<=", pd.Timestamp("2026-07-24"))]
        return frame

    monkeypatch.setattr(h.pd, "read_parquet", read)
    daily = h._daily(h.OUT, h.stats.END)
    result = h._performance(daily, dates)
    assert result["max_dd"] == pytest.approx(0.1)
    assert result["sharpe"] == pytest.approx(returns.mean() / returns.std(ddof=1) * np.sqrt(252))
    assert result["net_return"] == pytest.approx(0.08)
    with pytest.raises(ValueError, match="calendar"):
        h._performance(daily, dates[1:])
    daily.loc[1, "daily_return"] = 0
    with pytest.raises(ValueError, match="arithmetic"):
        h._performance(daily, dates)


def test_active_plan_counts_do_not_conflate_order_and_sizing():
    base = pd.DataFrame(
        {
            "signal_date": pd.to_datetime(["2021-01-04", "2021-01-04", "2021-01-05"]),
            "selection_rank": [1, 2, 1],
            "instrument_id": ["a", "b", "c"],
            "allocation_multiplier": [0.5, 0.5, 0.5],
        }
    )
    changed = base.copy()
    changed["instrument_id"] = ["b", "a", "c"]
    changed.loc[2, "allocation_multiplier"] = 1.0
    facts = h._active_changes(h._plans(base), h._plans(changed))
    assert facts["active_order_days"] == facts["active_risk_days"] == 1
    assert facts["active_first_rank_days"] == facts["active_second_rank_days"] == 1
    assert facts["active_union_days"] == 2
    dropped = h._active_changes(h._plans(base), h._plans(changed.iloc[:2]))
    assert dropped["active_order_days"] == 2
    assert dropped["active_risk_days"] == 1
    with pytest.raises(ValueError, match="dated plan"):
        h._plans(pd.concat([base, base]))


def test_only_eight_independent_resets_are_counted():
    values = [0.001] * 5 + [-0.004, 0.0, 0.001 * h.stats.TIE]
    assert h._outcomes(values) == {"reset_wins": 5, "reset_losses": 1, "reset_ties": 2}
    with pytest.raises(ValueError, match="reset history"):
        h._outcomes(values + [0.9])
    with pytest.raises(ValueError, match="reset history"):
        h._outcomes(values[:-1] + [np.nan])
