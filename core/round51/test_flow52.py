"""Synthetic market checks without any reference returns or private scores."""

import duckdb
import flow52 as f
import numpy as np
import pandas as pd
import pytest


def make_minutes():
    date = pd.Timestamp("2021-03-11")
    slots = [*range(570, 690), *range(780, 900)]
    clock = date.tz_localize("Asia/Shanghai") + pd.to_timedelta(slots, unit="m")
    bars = pd.DataFrame(
        {
            "trade_date": date,
            "instrument_id": "x",
            "open": 10.0,
            "close": 10.0,
            "high": 10.0,
            "low": 10.0,
            "volume": 0,
            "amount": 0.0,
            "bar_time": clock,
            "event_available_at": date.tz_localize("Asia/Shanghai")
            + pd.Timedelta(hours=15),
        }
    )
    bars.loc[0, ["high", "close", "volume", "amount"]] = [11, 11, 1, 10]
    bars.loc[1, ["high", "open", "volume", "amount"]] = [11, 11, 1, 2]
    return bars


def test_minutes_direction_absorption_and_price_location():
    bars = make_minutes()
    with duckdb.connect(config={"threads": 1}) as db:
        db.register("events", bars.loc[:0, f.KEYS].copy())
        db.register("bars", bars)
        result = f.minute_summary(db).iloc[0]
        assert result.ok and result.slots == 240
        assert result.liq_burst_bias == pytest.approx((100 - 4) / (100 + 4) - 8 / 12)
        assert result.liq_down_absorb == pytest.approx(2 / 12 - 0.5)
        assert result.liq_close_pressure == pytest.approx(8 / 12)
        delayed = bars.copy()
        delayed.loc[2, "event_available_at"] += pd.Timedelta(minutes=1)
        db.register("bars", delayed)
        assert not f.minute_summary(db).iloc[0].ok
        flat = bars.assign(open=10.0, high=10.0, low=10.0, close=10.0)
        db.register("bars", flat)
        result = f.minute_summary(db).iloc[0]
        assert (
            result.liq_burst_bias == 0
            and np.isnan(result.liq_down_absorb)
            and np.isnan(result.liq_close_pressure)
        )


def test_preceding_windows_publication_and_future_invariance():
    sessions = pd.bdate_range("2022-01-03", periods=12)
    keys = pd.DataFrame({"trade_date": sessions, "instrument_id": "x"})
    money = keys.assign(
        available_at=sessions,
        source_updated_at=sessions,
        net_inflow_l=10.0,
        net_inflow_xl=5.0,
        net_inflow_s=-12.0,
        inflow_l=15.0,
        outflow_l=5.0,
        inflow_xl=5.0,
        outflow_xl=0.0,
        inflow=50.0,
        outflow=50.0,
        main_net_inflow=15.0,
        inflow_s=2.0,
        outflow_s=14.0,
        turnover_value=100.0,
    )
    money.loc[10, ["inflow_l", "outflow_l"]] = [25.0, 15.0]
    raw = keys.assign(
        close=10.0,
        pre_close=11.0,
        amount=100.0,
        source_updated_at=sessions,
        paused=False,
    )
    with duckdb.connect(config={"threads": 1}) as db:
        db.register("trade_calendar", keys[["trade_date"]].assign(exchange="XSHE"))
        db.register("events", keys.iloc[[10]])
        db.register("daily_money_flow", money)
        db.register("daily_raw", raw)
        original = f.fund_summary(db)
        np.testing.assert_allclose(original[f.FUND].iloc[0], [0.12, 0.15, 0.2])
        money.loc[11, ["inflow_l", "main_net_inflow", "turnover_value"]] = 1e9
        raw.loc[11, "close"] = 12345
        db.register("daily_money_flow", money)
        db.register("daily_raw", raw)
        pd.testing.assert_frame_equal(original, f.fund_summary(db))
        money.loc[10, "available_at"] = sessions[11]
        db.register("daily_money_flow", money)
        result = f.fund_summary(db).iloc[0]
        assert np.isnan(result.flow_block_surprise_t)
        assert result.flow_opposed_p5 == pytest.approx(0.12)
        money.loc[9, "source_updated_at"] = sessions[11]
        db.register("daily_money_flow", money)
        assert f.fund_summary(db)[f.FUND].isna().all().all()


def test_replay_requires_authorization_and_only_returns_approved_columns(
    monkeypatch, tmp_path
):
    keys = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2024-01-02"]),
            "instrument_id": "x",
            "ignored": 10,
        }
    )
    auth = {
        "scope": "flow52",
        "phase": "REPLAY",
        "approved_columns": [f.FUND[0]],
        "through": "2026-07-24",
    }
    with pytest.raises(ValueError, match="Development cutoff"):
        f.compute(keys, f.FUND, tmp_path, "2024-01-02")
    with pytest.raises(ValueError, match="authorization"):
        f.replay_approved(keys, [f.FUND[0]], stock_root=tmp_path, authorization={})
    with pytest.raises(ValueError, match="approved"):
        f.replay_approved(keys, f.FUND, stock_root=tmp_path, authorization=auth)

    def mock(clean, fields, root, end):
        assert list(clean.columns) == f.KEYS
        assert fields == [f.FUND[0]]
        return clean.assign(**{fields[0]: 1.0}), []

    monkeypatch.setattr(f, "_compute", mock)
    assert list(
        f.replay_approved(keys, [f.FUND[0]], stock_root=tmp_path, authorization=auth)
    ) == f.KEYS + [f.FUND[0]]
