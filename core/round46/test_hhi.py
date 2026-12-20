"""Small deterministic checks of the pre-event feature and its data boundary."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from . import hhi


def _sample():
    dates = pd.date_range("2019-12-02", periods=25, freq="B")
    raw = pd.DataFrame(
        {
            "trade_date": dates,
            "instrument_id": "A",
            "paused": False,
            "pre_close": 3,
            "close": 4,
            "volume": 5,
        }
    )
    values = raw[hhi.KEYS].assign(
        turnover_rate=np.arange(1.0, 26.0),
        available_at=dates,
        source_updated_at=dates.tz_localize("UTC"),
    )
    return raw, values


def test_lag_and_window_do_not_include_current_day():
    raw, values = _sample()
    keys = raw[hhi.KEYS].iloc[[21]]
    original, revised = hhi._calculate(hhi._active(raw, values), keys)
    previous = np.arange(2.0, 22.0)
    assert original[0] == pytest.approx((previous**2).sum() / previous.sum() ** 2)
    assert revised == 0
    values.loc[[0, 21, 22, 23, 24], "turnover_rate"] = 9e5
    values.loc[10, "source_updated_at"] = pd.Timestamp("2021-01-01", tz="UTC")
    changed, revised = hhi._calculate(hhi._active(raw, values), keys)
    np.testing.assert_array_equal(original, changed)
    assert revised == 1


@pytest.mark.parametrize(
    ("field", "bad"), [("paused", True), ("volume", 0), ("pre_close", -1), ("close", 0)]
)
def test_skip_untraded_bars(field, bad):
    raw, values = _sample()
    raw.loc[10, field] = bad
    bars = hhi._active(raw, values)
    result, _ = hhi._calculate(bars, raw[hhi.KEYS].iloc[[20, 21]])
    prev = np.delete(np.arange(1.0, 22.0), 10)
    assert np.isnan(result[0])
    assert result[1] == pytest.approx((prev**2).sum() / prev.sum() ** 2)
    with pytest.raises(ValueError, match="Unmatched"):
        hhi._calculate(bars, raw[hhi.KEYS].iloc[[10]])


@pytest.mark.parametrize("case", ["late", "negative", "missing", "empty"])
def test_unavailable_does_not_shift_history(case):
    raw, values = _sample()
    if case == "late":
        values.loc[1, "available_at"] += pd.Timedelta(days=1)
    elif case == "negative":
        values.loc[1, "turnover_rate"] = -1.0
    elif case == "missing":
        values = values.drop(1)
    else:
        values.loc[:, "turnover_rate"] = 0.0
    bars = hhi._active(raw, values)
    result, _ = hhi._calculate(bars, raw[hhi.KEYS].iloc[[21, 22]])
    assert np.isnan(result[0])
    assert bool(np.isnan(result[1])) == (case == "empty")


def test_short_history_never_crosses_instruments():
    raw, values = _sample()
    bars = hhi._active(raw, values)
    second = bars.iloc[12:].assign(instrument_id="B")
    merged = pd.concat([second, bars], ignore_index=True)
    result, _ = hhi._calculate(merged, second[hhi.KEYS].tail(1))
    assert np.isnan(result[0])


def test_signed_slice_rejects_mutation_and_duplicates(tmp_path):
    raw, values = _sample()
    path = tmp_path / "panel.parquet"
    raw.loc[24, "trade_date"] = hhi.CUT + pd.Timedelta(days=1)
    raw.to_parquet(path, index=False)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(hhi._slice(path, sha)) == 24
    pd.concat([values, values]).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="Changed"):
        hhi._slice(path, sha)
    with pytest.raises(ValueError, match="duplicate"):
        hhi._slice(path, hashlib.sha256(path.read_bytes()).hexdigest())


def test_packed_replay_checks_missing_day_and_calendar_boundary(monkeypatch):
    raw, values = _sample()
    values["turnover_rate"] = 1.0
    bars = hhi._active(raw, values)
    monkeypatch.setattr(hhi, "WARMUP", pd.Timestamp("2019-01-01"))
    monkeypatch.setattr(hhi, "CUT", pd.Timestamp("2020-01-31"))
    monkeypatch.setattr(
        hhi, "_bars", lambda _, year: bars.loc[bars.trade_date.dt.year.eq(year)]
    )
    frame = raw[hhi.KEYS].iloc[[18, 21, 24]].assign(hhi_pre=[np.nan, 0.05, 0.05])
    assert hhi._rebuild([], frame) == (0.0, 0)
    frame.loc[24, "hhi_pre"] = np.nextafter(0.05, np.inf)
    with pytest.raises(AssertionError):
        hhi._rebuild([], frame)
