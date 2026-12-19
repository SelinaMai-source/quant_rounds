"""Synthetic fixed-quantity attribution and cash timing tests."""

import json

import pandas as pd
import pytest

from core.round40.fixed_lots import (
    KEY,
    STATE,
    _balances,
    _bind,
    _diagnostics,
    _scale,
    reconstruct,
)


def _case():
    d = pd.date_range("2024-01-02", periods=4)
    orders = pd.DataFrame(
        [(d[0], "A", 1.0), (d[0], "B", 0.9), (d[1], "C", 1.0)],
        columns=KEY + ["score"],
    )
    target = pd.DataFrame(
        [(d[0], "B", True, True)], columns=KEY + ["trigger_half", "trigger_skip"]
    )
    trades = pd.DataFrame(
        [
            (d[0], "A", d[1], d[2], 100, 20.0, 25.0),
            (d[0], "B", d[1], d[2], 300, 10.0, 12.0),
            (d[1], "C", d[2], d[3], 100, 10.0, 9.5),
        ],
        columns=KEY
        + ["entry_date", "actual_exit_date", "initial_quantity", "entry_price", "exit_price"],
    )
    trades = trades.assign(
        sleeve_id=0,
        exit_phase="close",
        cash_dividend=0.0,
        exit_quantity=trades.initial_quantity,
        buy_commission=3.0,
        buy_transfer_fee=0.0,
        sell_commission=2.0,
        sell_transfer_fee=0.0,
        stamp_tax=1.0,
        buy_cost=trades.initial_quantity * trades.entry_price + 3.0,
        sell_proceeds=trades.initial_quantity * trades.exit_price - 3.0,
    )
    trades["ret"] = trades.sell_proceeds / trades.buy_cost - 1
    positions = pd.DataFrame(
        [
            (d[0], "A", d[1], 0, 100, 21.0, 2100.0),
            (d[0], "B", d[1], 0, 300, 11.0, 3300.0),
            (d[1], "C", d[2], 0, 100, 10.0, 1000.0),
        ],
        columns=KEY + STATE + ["quantity", "last_close", "market_value"],
    )
    # Day 2 pays 1003 before receiving 6094. Day 3 receives 947.
    states = pd.DataFrame(
        [
            (day, 0, cash, mark)
            for day, cash, mark in zip(
                d,
                [150000.0, 144994.0, 150085.0, 151032.0],
                [0.0, 5400.0, 1000.0, 0.0],
                strict=True,
            )
        ]
        + [(day, 1, 150000.0, 0.0) for day in d],
        columns=STATE + ["cash", "market_value"],
    )
    states["equity"] = states.cash + states.market_value
    nav = (
        states.groupby("trade_date", as_index=False)[["cash", "market_value", "equity"]]
        .sum()
        .rename(columns={"equity": "total_asset"})
    )
    return {
        "orders": orders,
        "target": target,
        "trades": trades,
        "positions": positions,
        "nav": nav,
        "sleeve_states": states,
    }


def test_proportional_fees_marks_and_unaffected_fills():
    data = _case()
    out = reconstruct(**data)
    json.dumps(out, allow_nan=False)
    cases = out["cases"]
    assert all(c["self_financing"] and c["unchanged_rank1_fills"] == 2 for c in cases.values())
    assert set(cases["R7_REF"]["max_abs_daily_error"].values()) == {0.0}
    assert cases["R7_REF"]["performance"]["terminal_asset"] == 301032.0
    assert cases["P2_HALF"]["performance"]["terminal_asset"] == 300636.0
    assert cases["P2_SKIP"]["performance"]["terminal_asset"] == 300438.0
    t = _bind(data["orders"], data["target"], data["trades"])
    qty = _scale(t, "P2_HALF")
    assert qty.tolist() == [100, 100, 100]
    b = _balances(t, data["positions"], qty, pd.DatetimeIndex(data["nav"].trade_date))
    assert b.market_value.iloc[2] == 3200.0
    assert b.cash.iloc[2] == 146996.0
    assert b.opening_after_buys.iloc[4] == 145993.0


def test_no_borrowing_from_other_sleeve_or_close_exit():
    data = _case()
    t = _bind(data["orders"], data["target"], data["trades"])
    days = pd.DatetimeIndex(data["nav"].trade_date)
    t.loc[2, "buy_cost"] = 145000.0
    b = _balances(t, data["positions"], _scale(t, "R7_REF"), days)
    # Closing balances and aggregate opening balance are positive every day.
    assert b.cash.gt(0).all()
    assert b.groupby(level=0).opening_after_buys.sum().gt(0).all()
    out = _diagnostics(b)
    assert not out["self_financing"] and out["performance"] is None
    assert out["sleeves"]["1"]["deficit_days"] == 0
    assert out["worst_sleeve_by_day"]["max_deficit"] == 6.0
    assert out["worst_sleeve_by_day"]["first_deficit_date"] == "2024-01-04"


def test_no_promotion_or_adjustment_when_second_unchanged():
    data = _case()
    data["target"]["trigger_half"] = False
    cases = reconstruct(**data)["cases"]
    assert cases["P2_HALF"]["performance"] == cases["R7_REF"]["performance"]
    assert cases["P2_HALF"]["unchanged_rank2_fills"] == 1
    t = _bind(data["orders"], data["target"], data["trades"])
    t.loc[1, "trigger_half"] = True
    t.loc[1, "initial_quantity"] = 100
    assert _scale(t, "P2_HALF").tolist() == [100, 0, 100]
    t.loc[0, "trigger_half"] = True
    with pytest.raises(ValueError, match="first-place"):
        _scale(t, "P2_HALF")


@pytest.mark.parametrize(
    "field,col,value",
    [
        ("target", "instrument_id", "A"),
        ("trades", "cash_dividend", 2.0),
        ("trades", "exit_phase", "open"),
        ("trades", "buy_cost", 1.0),
        ("positions", "quantity", 0),
        ("nav", "cash", 0.0),
        ("sleeve_states", "equity", 0.0),
    ],
)
def test_unexplained_cash_or_ledger_changes_fail(field, col, value):
    data = _case()
    data[field].loc[0, col] = value
    with pytest.raises(ValueError):
        reconstruct(**data)
