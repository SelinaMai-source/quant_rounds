"""Standalone sleeve tests on artificial marks only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.round42 import sleeve as s


def example(days=14, names=50):
    dates = pd.bdate_range("2024-12-19", periods=days)
    ids = pd.Index([f"S{x:03}" for x in range(names)])

    def dense(v):
        return np.full((days, names), v, dtype=float)

    return s.Market(
        dates,
        ids,
        dense(10.0),
        dense(10.0),
        dense(1.0),
        dense(11.0),
        dense(9.0),
        dense(False).astype(bool),
        dense(True).astype(bool),
        np.full(names, days, dtype=int),
    )


def panel(m):
    index = pd.MultiIndex.from_product(
        [m.dates, m.symbols], names=["signal_date", "instrument_id"]
    )
    values = np.tile(np.arange(len(m.symbols), dtype=float), len(m.dates))
    return pd.DataFrame({f"{i:064x}": values for i in range(s.COUNT)}, index=index)


def test_eligibility_and_deterministic_ties():
    m = example()
    f = panel(m)
    m.eligible[0, -1] = False
    f.iloc[-1 + len(m.symbols) - 1, 1] = np.nan
    choices, audit = s.plans(m, f)
    assert set(choices) == {1, 6, 11} and choices[1][0] == 47
    assert len(choices[1]) == 40 and audit["selected"] == 120
    f.iloc[:, :] = 1.0
    assert s.plans(m, f)[0][1] == tuple(range(40))


def test_missing_input_and_shuffle_controls():
    m = example()
    f = panel(m)
    no_orders, _ = s.plans(m, f, "ALLNAN")
    nav, trades, detail = s.simulate(m, no_orders, "S0")
    assert nav.total_asset.eq(s.CAPITAL).all() and trades.empty and detail["fees"] == 0
    original = s.plans(m, f)[0]
    shuffled = s.plans(m, f, "SHUFFLE")[0]
    assert shuffled != original and shuffled == s.plans(m, f, "SHUFFLE")[0]
    base = s.simulate(m, original, "S0")[0]
    assert s.audit_future(m, f, original, base)["passed"]


def test_same_day_notice_not_applied_before_effective_date():
    m = example(names=2)
    events = pd.DataFrame(
        {
            "instrument_id": [m.symbols[0]] * 2,
            "state_code": [2, 1],
            "name": ["*ST A", "A"],
            "known_at": [m.dates[2], m.dates[4]],
            "effective_from": [m.dates[1], m.dates[6]],
        }
    )
    result = s.state_mask(m.dates, m.symbols, events)
    assert np.array_equal(np.flatnonzero(result[:, 0]), np.arange(2, 6))
    assert not result[:, 1].any()


def test_limit_up_order_is_not_replaced():
    m = example()
    m.opening[1, 3] = 11.0
    choice = {1: tuple(range(40))}
    s0, t0, d = s.simulate(m, choice, "S0")
    assert d["terminal_positions"] == 39 and d["events"]["limit_up_buys"] == 1
    assert d["terminal_market_value"] == pytest.approx(39 * 7500)
    pd.testing.assert_frame_equal(s.simulate(m, choice, "S3")[0], s0, check_exact=True)
    assert t0.empty and d["minimum_cash"] > 0


def test_suspension_and_limit_down_defer_until_first_open():
    m = example(names=1)
    m.paused[6, 0] = True
    m.opening[7, 0] = 9.0
    nav, t, info = s.simulate(m, {1: (0,), 6: ()}, "S0")
    assert t.actual_exit_date.tolist() == [m.dates[8]]
    assert t.ret.iloc[0] == pytest.approx(0.999 / 1.001 - 1)
    assert info["events"]["deferred_unavailable_sells"] == 1
    assert info["events"]["deferred_limit_down_sells"] == 1
    assert nav.total_asset.iloc[-1] == pytest.approx(s.CAPITAL - 15.0)
    assert info["stale_position_days"] == 1 and info["terminal_positions"] == 0


def test_adjusted_unit_split_and_unrealized_terminal_mark():
    m = example(names=1)
    m.opening[2:] /= 2
    m.closing[2:] /= 2
    m.adj[2:] *= 2
    m.lower[2:] /= 2
    m.upper[2:] /= 2
    nav, t, info = s.simulate(m, {1: (0,)}, "S0")
    assert nav.total_asset.iloc[1:].eq(s.CAPITAL - 7.5).all()
    assert t.empty and info["terminal_market_value"] == pytest.approx(7500)
    assert info["terminal_unrealized_pnl"] == pytest.approx(-7.5)


def test_known_delisting_is_not_an_earlier_universe_exclusion():
    m = example(names=1)
    m.paused[5:, 0] = True
    m.delisted[0] = 8
    nav, t, info = s.simulate(m, {1: (0,), 6: ()}, "S0")
    assert info["delisting_writeoffs"] == 1 and info["delisting_mark_lost"] == 7500
    assert t.actual_exit_date.iloc[0] == m.dates[8] and t.ret.iloc[0] == -1
    assert nav.total_asset.iloc[-1] == pytest.approx(s.CAPITAL - 7507.5)


def test_stress_applies_only_to_new_buys():
    m = example(names=1)
    m.opening[1, 0] = 10.95
    orders = {1: (0,)}
    for scenario, expected in [
        ("S0", 7.5),
        ("S1", 15.0),
        ("S2", 22.5),
        ("S4", 3.75),
        ("S5", 0.0),
    ]:
        _, _, audit = s.simulate(m, orders, scenario)
        assert audit["fees"] == pytest.approx(expected)
    m.opening[1, 0] = 10.0
    m.opening[6, 0] = 10.95
    _, t, _ = s.simulate(m, {1: (0,), 6: ()}, "S5")
    assert t.actual_exit_date.tolist() == [m.dates[6]]


def test_locked_position_does_not_create_borrowing():
    m = example(names=80)
    m.paused[6:, 0] = True
    _, _, info = s.simulate(m, {1: tuple(range(40)), 6: tuple(range(40, 80))}, "S0")
    assert info["minimum_cash"] >= 0 and info["accounting_max_abs_error"] < 1e-5
    assert info["terminal_positions"] == 41
    assert info["terminal_deferred_sells"] == 1 and info["terminal_stale_names"] == 1
    assert info["terminal_stale_market_value"] == pytest.approx(7500 / 1.001)


def test_output_contract_in_memory(monkeypatch):
    market = example(days=24)
    saved = {}
    monkeypatch.setattr(s, "load_market", lambda: market)

    def capture(df, path, index):
        assert not index
        saved[path] = tuple(df.columns)

    with monkeypatch.context() as mp:
        mp.setattr(pd.DataFrame, "to_parquet", capture)
        mp.setattr(Path, "mkdir", lambda self, **kwargs: None)
        mp.setattr(Path, "read_bytes", lambda self: b"ledger")
        report = s.run(panel(market), Path("synthetic"))
    json.dumps(report, allow_nan=False)
    assert len(saved) == 16 and set(report["scenarios"]) == set(s.SCENARIOS + s.CONTROLS)
    assert set(saved.values()) == {("trade_date", "total_asset"), ("actual_exit_date", "ret")}


def test_older_late_notice_does_not_overwrite_newer_state():
    m = example(names=1)
    events = pd.DataFrame(
        {
            "instrument_id": [m.symbols[0]] * 2,
            "name": ["*ST X", "X"],
            "state_code": [2, 1],
            "effective_from": [m.dates[0], m.dates[2]],
            "known_at": [m.dates[4], m.dates[2]],
        }
    )
    assert not s.state_mask(m.dates, m.symbols, events).any()


def test_future_guard_detects_selector_using_last_row(monkeypatch):
    m = example()
    f = panel(m)
    original = s.plans(m, f)[0]
    base = s.simulate(m, original, "S0")[0]
    normal = s.plans

    def flawed(market, data):
        revised, _ = normal(market, data)
        if data.iloc[-1, 0] < 0:
            revised[1] = ()
        return revised, {}

    monkeypatch.setattr(s, "plans", flawed)
    with pytest.raises(ValueError, match="Earlier selection"):
        s.audit_future(m, f, original, base)
