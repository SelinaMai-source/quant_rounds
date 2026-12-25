"""Synthetic boundaries and timing checks for daily, industry and opening projections."""

import numpy as np
import pandas as pd
import pytest

from features import (
    DAILY,
    DAY,
    ID,
    IND,
    KEY,
    OPEN,
    SECTOR,
    SWITCH,
    assign_sector,
    daily,
    industry,
    opening,
    yearly,
)


def test_exchange_windows_exclude_today_and_following_session():
    days = pd.bdate_range("2021-01-04", periods=62)
    close = np.full(len(days), 10.0)
    close[40:60] = 10.0 * np.cumprod(1 + np.linspace(-0.01, 0.01, 20))
    close[60] = 11.0
    prior = np.r_[10.0, close[:-1]]
    price = np.full(len(days), 10.0)
    price[0] = 12.0
    frame = pd.DataFrame(
        {
            DAY: days,
            ID: "A",
            "high": 13.0,
            "low": 9.0,
            "close": close,
            "pre_close": prior,
            "volume": 100,
            "amount": price * 100,
            "paused": False,
            "limit_up": 11.0,
            "adjustment_factor": 1.0,
            "close_post": close,
        }
    )
    event = frame.loc[[60], KEY].reset_index(drop=True)
    result = daily(event, frame, days)
    assert result.at[0, DAILY[0]] == pytest.approx(1200 / (1200 + 59 * 1000))
    returns = close[40:60] / prior[40:60] - 1
    assert result.at[0, DAILY[1]] == pytest.approx(
        returns[-5:].std(ddof=1) / returns.std(ddof=1)
    )
    frame.loc[60:, "amount"] = 1e8
    frame.loc[61, "close"] = 9.0
    pd.testing.assert_frame_equal(result, daily(event, frame, days))
    assert daily(event, frame.drop(50), days)[DAILY].isna().all().all()


def test_membership_dual_clock():
    days = pd.DatetimeIndex(
        [SWITCH - pd.Timedelta(days=3), SWITCH, SWITCH + pd.Timedelta(days=1)]
    )
    keys = pd.DataFrame({DAY: days, ID: "A"})
    history = pd.DataFrame(
        {
            ID: ["A", "A"],
            SECTOR: ["old", "new"],
            "classification": ["SW_L1:SW", "SW_L1:V2021"],
            "effective_from": days[0],
            "known_at": [days[0], days[-1]],
            "effective_to": pd.NaT,
        }
    )
    values = assign_sector(keys, history)[SECTOR]
    assert values[0] == "old" and pd.isna(values[1]) and values[2] == "new"


def test_touch_seal_excess_and_other_stock_only():
    days = pd.bdate_range("2020-02-03", periods=2)
    bars = pd.DataFrame(
        {
            DAY: [days[0], days[1], days[1], days[1]],
            ID: ["A", "A", "B", "C"],
            "volume": 123,
            "paused": False,
            "limit_up": 11.0,
            "high": 11.0,
            "close": [11, 11, 11, 10],
        }
    )
    industry_map = pd.DataFrame(
        {
            ID: ["A", "B", "C"],
            SECTOR: ["bank", "bank", "energy"],
            "classification": "SW_L1:SW",
            "effective_from": days[0],
            "known_at": days[0],
            "effective_to": pd.NaT,
        }
    )
    result = industry(bars.iloc[1:3][KEY], bars, days, industry_map)
    np.testing.assert_allclose(result[IND[0]], 1 - 2 / 3)
    assert result[IND[1]].tolist() == [0.0, 1.0]


def test_next_open_is_a_distinct_clock_and_never_rolls():
    days = pd.bdate_range("2023-12-27", periods=3)
    signals = pd.DataFrame(
        {DAY: [days[0]] * 4 + [days[2]], ID: list("ABCDA"), SECTOR: list("xxxzx")}
    )
    bars = pd.DataFrame(
        {
            DAY: [days[1]] * 4 + [days[2]],
            ID: list("ABCDC"),
            "open": [11, 9, 6, 8, 10],
            "pre_close": 10,
            "paused": [False, False, True, False, False],
        }
    )
    x = opening(signals, bars, days)
    np.testing.assert_allclose(x[OPEN[0]], [0.1, -0.1, np.nan, -0.2, np.nan], equal_nan=True)
    np.testing.assert_allclose(x[OPEN[1]], [0.1, -0.1, np.nan, np.nan, np.nan], equal_nan=True)


def test_post_development_partition_rejected_before_read(tmp_path):
    with pytest.raises(ValueError, match="outside development"):
        yearly(tmp_path, "daily_raw", 2024, ["open"])
