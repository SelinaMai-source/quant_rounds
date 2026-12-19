"""Synthetic timing, missing-data and unit checks for the minute diagnostic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.round41 import auction as a


def bars(day, symbol):
    stamp = (
        (day + pd.to_timedelta(a.MINUTES, unit="min")).tz_localize(a.LOCAL).tz_convert("UTC")
    )
    return pd.DataFrame(
        {
            "instrument_id": symbol,
            "bar_time": stamp,
            "event_available_at": (day + pd.Timedelta(hours=15))
            .tz_localize(a.LOCAL)
            .tz_convert("UTC"),
            "close": 10.0,
            "high": 10.0,
            "amount": 1.0,
        }
    )


def panel(symbols):
    return pd.DataFrame({"signal_date": a.LAST, "instrument_id": symbols, "limit_up": 10.0})


def test_timestamp_grid_and_no_symbol_leakage():
    z = bars(a.LAST, "Z")
    c = bars(a.LAST, "A")
    z.loc[20:22, "close"] = 9.0
    z.loc[90, "close"] = 9.0
    z.loc[119, "close"] = 9.0
    x = pd.concat([c, z]).sample(frac=1.0, random_state=4)
    data, record = a.measure(a.LAST, panel(["Z", "A", "M"]), x)
    assert record["complete_sessions"] == 2
    assert record["bars_0925"] == record["bars_0920"] == 0
    assert data[a.COUNT].iloc[:2].tolist() == [3.0, 0.0]
    assert data.loc[2, [a.COUNT, a.POST]].isna().all()


def test_after_touch_excludes_entire_touch_bar():
    x = bars(a.LAST, "T")
    x.loc[:10, "close"] = 9.0
    x.loc[:9, "high"] = 9.0
    x.loc[10, "amount"] = 1001.0
    result, _ = a.measure(a.LAST, panel(["T"]), x)
    assert result.loc[0, a.POST] == pytest.approx(229 / 1240)
    assert result.loc[0, a.COUNT] == 0
    x.loc[:238, ["high", "close"]] = 9.0
    result, _ = a.measure(a.LAST, panel(["T"]), x)
    assert result.loc[0, a.POST] == 0.0


def test_missing_inconsistent_and_duplicate_minute():
    x = bars(a.LAST, "T")
    for broken in (None, x.iloc[:-1], pd.concat([x.iloc[1:], x.iloc[-1:]])):
        result, _ = a.measure(a.LAST, panel(["T"]), broken)
        assert result[[a.COUNT, a.POST]].isna().all().all()
    x.loc[0, "high"] = 11.0
    result, _ = a.measure(a.LAST, panel(["T"]), x)
    assert result[[a.COUNT, a.POST]].isna().all().all()


@pytest.mark.parametrize("bad", [np.nan, -1.0, np.inf])
def test_missing_amount_does_not_discard_price_transitions(bad):
    x = bars(a.LAST, "T")
    x.loc[89, "amount"] = bad
    x.loc[120, "close"] = 9.0
    result, _ = a.measure(a.LAST, panel(["T"]), x)
    assert result.loc[0, a.COUNT] == 1
    assert np.isnan(result.loc[0, a.POST])


def test_embargo_and_event_availability():
    for bad in [a.FIRST - pd.Timedelta(days=1), a.LAST + pd.Timedelta(days=1)]:
        with pytest.raises(ValueError, match="Outside development"):
            a.read_minutes(None, bad, [])
    with pytest.raises(ValueError, match="Year outside"):
        a.limits(a.LAST.year + 1)
    x = bars(a.LAST, "T")
    x.loc[1, "event_available_at"] += pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="Noncausal"):
        a.measure(a.LAST, panel(["T"]), x)


def test_assembly_projects_keys_and_never_fabricates_auction(monkeypatch):
    p = panel(["T", "Z"])
    monkeypatch.setattr(a, "limits", lambda year: (None, p))
    monkeypatch.setattr(a, "read_minutes", lambda root, day, names: bars(day, "T"))
    frame, annual = a.assemble(p[a.KEY].copy())
    pd.testing.assert_frame_equal(frame[a.KEY], p[a.KEY])
    assert frame[a.UNAVAILABLE].isna().all().all()
    assert frame[a.COUNT].isna().sum() == 1
    assert annual[str(a.LAST.year)]["keys"] == 2


def test_unsealed_close_flagged_not_filled():
    x = bars(a.LAST, "T")
    x.loc[239, "close"] = 9.99
    result, audit = a.measure(a.LAST, panel(["T"]), x)
    assert audit["invalid_price_sessions"] == audit["final_below_limit"] == 1
    assert result[[a.COUNT, a.POST]].isna().all().all()
