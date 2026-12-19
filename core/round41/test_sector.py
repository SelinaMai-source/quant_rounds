"""No labels, network, or account inputs are needed for these timing tests."""

import numpy as np
import pandas as pd
import pytest

from core.round41 import sector as s


def test_industry_as_of_exclusive_end_and_classification_change():
    dates = pd.to_datetime(["2021-12-09", "2021-12-10", "2021-12-13", "2021-12-14"])
    history = pd.DataFrame(
        {
            "instrument_id": ["A", "A"],
            "industry_id": ["old", "new"],
            "classification": ["SW_L1:SW", "SW_L1:V2021"],
            "effective_from": [dates[0], dates[0]],
            "known_at": [dates[0], dates[3]],
            "effective_to": [dates[1], pd.NaT],
        }
    )
    observed = pd.DataFrame({s.DAY: dates, s.ID: "A"})
    assigned = s.assign_sector(observed, history)
    assert assigned.industry_id.fillna("unknown").tolist() == [
        "old",
        "unknown",
        "unknown",
        "new",
    ]
    with pytest.raises(ValueError, match="Overlapping"):
        s.assign_sector(observed, pd.concat([history, history.iloc[:1]]))


def test_market_closes_count_adjacent_sessions_across_weekend():
    days = pd.to_datetime(["2017-12-29", "2018-01-02", "2018-01-03"])
    market = pd.DataFrame(
        {
            s.DAY: days[[0, 1, 2, 0, 2, 2, 2]],
            s.ID: list("AAABBCD"),
            "open": 9.0,
            "close": 10.0,
            "limit_up": 10.0,
            "volume": [1, 1, 1, 1, 1, 1, 0],
            "paused": [False] * 5 + [True, False],
        }
    )
    output = s.closing_limits(market, days)
    assert output[s.ID].tolist() == ["A", "A", "B"]
    assert output.high_board.tolist() == [True, True, False]


def test_complete_sector_ranking_and_another_high_board():
    x = pd.DataFrame(
        {
            s.DAY: s.START,
            s.ID: list("ABCDE"),
            "industry_id": ["1", "1", "1", "2", "2"],
            "high_board": [False, True, False, False, False],
            s.FIRST: [0.0, 50.0, 50.0, 30.0, np.nan],
        }
    )
    y = s.rank_and_assist(x)
    np.testing.assert_allclose(y[s.RANK], [1 / 3, 2.5 / 3, 2.5 / 3, np.nan, np.nan])
    np.testing.assert_allclose(y[s.HIGH], [1, 0, 1, 0, 0])
    x.loc[1, "industry_id"] = None
    y = s.rank_and_assist(x)
    assert y[s.RANK].isna().all() and y[s.HIGH].isna().all()


def _bars():
    zero = s.START.tz_localize("Asia/Shanghai")
    times = zero + pd.to_timedelta(np.r_[np.arange(570, 690), np.arange(780, 900)], unit="min")
    bars = pd.DataFrame(
        {
            s.DAY: s.START,
            s.ID: "A",
            "bar_time": times.tz_convert("UTC"),
            "event_available_at": (zero + pd.Timedelta(hours=15)).tz_convert("UTC"),
            "close": np.where(np.arange(240) >= 120, 10.0, 9.0),
        }
    )
    limits = pd.DataFrame([{s.DAY: s.START, s.ID: "A", "limit_up": 10.0, "open": 9.0}])
    return bars, limits


def test_lunch_excluded_and_first_minute_proxy():
    bars, limits = _bars()
    assert s.minute_proxy(bars, limits)[0][s.FIRST].item() == 121
    bars.loc[0, "close"] = 10.0
    assert s.minute_proxy(bars, limits)[0][s.FIRST].item() == 1
    limits["open"] = 10.0
    assert s.minute_proxy(bars, limits)[0][s.FIRST].item() == 0


def test_late_release_and_duplicate_times_do_not_fill_missing_slots():
    bars, limits = _bars()
    bars.loc[1, "event_available_at"] += pd.Timedelta(minutes=1)
    output, audit = s.minute_proxy(bars, limits)
    assert output[s.FIRST].isna().all() and audit["unavailable_at_close"] == 1
    malformed = pd.concat([bars, bars.iloc[:1]], ignore_index=True)
    output, audit = s.minute_proxy(malformed, limits)
    assert output[s.FIRST].isna().all() and audit["incomplete_grids"] == 1


def test_gap_own_included_minimum_two_no_full_day_liquidity():
    days = pd.to_datetime(["2023-12-27", "2023-12-28", "2023-12-29"])
    candidates = pd.DataFrame(
        {
            s.DAY: days[[0, 0, 0, 0, 0, 2]],
            s.ID: list("ABCDEF"),
            "next1_date": [days[1], days[1], days[1], days[2], days[1], pd.NaT],
        }
    )
    market = pd.DataFrame(
        {
            s.DAY: days[[1, 1, 1, 2, 1]],
            s.ID: list("ABCDE"),
            "open": [11.0, 10.0, 9.0, 11.0, 9.0],
            "pre_close": 10.0,
            "paused": [False, False, False, False, True],
            "volume": 0,
        }
    )
    x = s.opening_gaps(candidates, market, days)
    np.testing.assert_allclose(x.gap, [0.1, 0, -0.1, np.nan, np.nan, np.nan], atol=1e-12)
    x["industry_id"] = ["1", "1", "2", "2", "2", "1"]
    np.testing.assert_allclose(
        s.sector_gaps(x), [0.05, -0.05, np.nan, np.nan, np.nan, np.nan], atol=1e-12
    )


def test_candidate_keys_include_last_session_but_never_read_later_open(monkeypatch):
    def read(path, columns, filters):
        assert ("trade_date", ">=", s.START) in filters and (
            "trade_date",
            "<=",
            s.END,
        ) in filters
        assert not any("label" in field for field in columns)
        data = pd.DataFrame(
            {
                "trade_date": [s.START, s.END],
                s.ID: ["A", "A"],
                "is_first_board_hard": True,
                "next1_date": [s.START + pd.Timedelta(days=1), pd.NaT],
            }
        )
        if "next1_date" in columns:
            assert ("next1_date", "<=", s.END) in filters
            data = data.iloc[:1]
        return data[columns]

    monkeypatch.setattr(s, "read", read)
    result = s.candidates()
    assert len(result) == 2 and pd.isna(result.next1_date.iloc[-1])
