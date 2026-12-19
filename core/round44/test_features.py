"""Synthetic PIT, exact-window and release-prefix tests."""

import numpy as np
import pandas as pd
import pytest

from core.round44 import features as f


def make_minutes():
    day = pd.Timestamp("2017-01-05")
    zero = day.tz_localize("Asia/Shanghai").tz_convert("UTC")
    market = pd.DataFrame({f.DAY: [day], f.ID: ["a"], "open": [9.0], "limit_up": [10.0]})
    prices = np.full(240, 9.0)
    prices[120:] = 10.0
    prices[165:175] = 9.0
    bars = pd.DataFrame(
        {
            f.DAY: day,
            f.ID: "a",
            "bar_time": zero + pd.to_timedelta(f.auction.MINUTES, unit="min"),
            "event_available_at": zero + pd.Timedelta(hours=15),
            "close": prices,
            "high": prices,
            "amount": 1.0,
        }
    )
    bars.loc[59, "high"] = 10.0
    return bars, market


def test_seal_count_touch_exclusion_and_industry_clock():
    bars, m = make_minutes()
    z = f.minute_values(bars.sample(frac=1, random_state=8), m).iloc[0]
    assert z.fb_open_count == 1
    assert z.fb_after_seal_amt_ratio == pytest.approx(180 / 240)
    assert z[f.sector.FIRST] == 121
    bars.loc[0, ["high", "close"]] = 10
    m.loc[0, "open"] = 10
    z = f.minute_values(bars, m).iloc[0]
    assert z[f.sector.FIRST] == 0
    assert z.fb_open_count == 2


@pytest.mark.parametrize("reason", ["late", "early", "duplicate", "off_grid", "missing"])
def test_faulty_minute_grid_cannot_substitute_for_continuous_session(reason):
    bars, m = make_minutes()
    if reason == "late":
        bars.loc[10, "event_available_at"] += pd.Timedelta(seconds=1)
    elif reason == "early":
        bars.loc[10, "event_available_at"] = bars.loc[10, "bar_time"]
    elif reason == "duplicate":
        bars.loc[10, "bar_time"] = bars.loc[11, "bar_time"]
    elif reason == "off_grid":
        bars.loc[10, "bar_time"] += pd.Timedelta(seconds=1)
    else:
        bars = bars.drop(index=10)
    assert f.minute_values(bars, m).empty


def test_no_streak_across_missing_session_and_independent_time_rank():
    days = pd.bdate_range("2016-12-30", periods=3)
    bars = pd.DataFrame(
        {
            f.DAY: days[[0, 1, 2, 0, 2]],
            f.ID: list("aaabb"),
            "open": 9.0,
            "close": 10.0,
            "limit_up": 10.0,
            "volume": 10,
            "paused": False,
        }
    )
    got = f.limits(bars, days, 2017)
    assert list(got.high_board) == [True, True, False]
    got["industry_id"] = "sector"
    got[f.sector.FIRST] = [5.0, 1.0, 5.0]
    ranked = f.sector.rank_and_assist(got)
    assert ranked.ind_seal_time_rank.tolist() == [1.0, 0.5, 1.0]
    assert ranked.ind_has_high_board.tolist() == [0.0, 0.0, 1.0]


def test_flow_requires_both_clocks_and_positive_denominator():
    day = pd.Timestamp("2020-01-01")
    x = pd.DataFrame(
        {
            f.DAY: day,
            f.ID: list("abcdef"),
            "available_at": [day, day, day + pd.Timedelta(days=1), day, day, day],
            "source_updated_at": pd.to_datetime(
                [
                    "2020-01-01 15:59:59",
                    "2020-01-01 16:00:00",
                    "2020-01-01 10:30:00",
                    None,
                    "2020-01-01 10:30:00",
                    "2020-01-01 10:30:00",
                ],
                utc=True,
            ),
            "net_inflow_xl": 4.0,
            "net_inflow_l": 2.0,
            "net_in_open": -2.0,
            "net_in_close": 1.0,
            "turnover_value": [10.0, 10.0, 10.0, 10.0, 0.0, np.inf],
        }
    )
    vals = f.flow_values(x)
    np.testing.assert_allclose(vals[f.MONEY].iloc[0], [0.2, -0.2, 0.1])
    assert vals[f.MONEY].iloc[1:].isna().all().all()
    with pytest.raises(ValueError, match="time zone"):
        f.flow_values(x.assign(source_updated_at=x.source_updated_at.dt.tz_localize(None)))


def test_daily_inputs_ignore_every_later_price_and_require_calendar_window():
    days = pd.bdate_range("2014-01-02", periods=161)
    bars = pd.DataFrame(
        {
            f.DAY: days,
            f.ID: "a",
            "open": 10.0,
            "close": 10.0,
            "low": 9.0,
            "high": 12.0,
            "amount": 1000.0,
            "volume": 100.0,
            "pre_close": 10.0,
            "limit_up": 11.0,
            "paused": False,
            "close_post": 10.0,
            "adjustment_factor": 1.0,
        }
    )
    bars.loc[119, "amount"] = 1200.0
    bars.loc[120, ["close", "close_post"]] = 11.0
    signals = bars.loc[[120], f.KEY]
    one = f.daily_features(signals, bars, days)
    assert one.chip_overhang_60d.item() == pytest.approx(1200.0 / 60200.0)
    assert one.fb_close_to_vwap.item() == pytest.approx(0.1)
    bars.loc[121:, "amount"] = np.nan
    bars.loc[121:, "close"] = 5000
    pd.testing.assert_frame_equal(one, f.daily_features(signals, bars, days), check_exact=True)
    assert f.daily_features(signals, bars.drop(index=90), days).chip_overhang_60d.isna().all()


def test_only_bounded_key_columns_requested(monkeypatch):
    seen = []

    def fake_read(path, fields, filters):
        assert fields == ["trade_date", "instrument_id"]
        assert filters == [("trade_date", ">=", f.FIRST), ("trade_date", "<=", f.DEV)]
        seen.append(path.name)
        return pd.DataFrame({"trade_date": [pd.Timestamp("2015-01-05")], f.ID: ["a"]})

    monkeypatch.setattr(f, "read", fake_read)
    assert len(f.keys(f.DEV)) == 1 and len(set(seen)) == 4
    with pytest.raises(ValueError, match="outside release"):
        f.annual("daily_raw", [], 2024, f.DEV)
    with pytest.raises(ValueError, match="Unexpected release"):
        f.build("2024-01-01")


def test_later_materialization_must_reproduce_every_earlier_value(monkeypatch):
    before = pd.DataFrame({f.DAY: [f.DEV], f.ID: ["a"], f.MINUTE[0]: [1.0]})
    after = before.assign(fb_open_count=0.0)
    monkeypatch.setattr(f, "build", lambda end: after)
    monkeypatch.setattr(pd, "read_parquet", lambda path: before)
    with pytest.raises(AssertionError):
        f.run(f.FULL)
