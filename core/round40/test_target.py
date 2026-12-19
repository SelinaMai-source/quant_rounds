"""Synthetic inputs only, with no dependence on execution data or holding returns."""

import json

import numpy as np
import pandas as pd
import pytest

from core.round40.target import FACTORS, KEY, interception_report, target_orders


def _panel(n=61, dates=None):
    dates = pd.date_range("2018-01-02", periods=n, freq="3D") if dates is None else dates
    idx = pd.MultiIndex.from_product([dates, ["D", "C", "B", "A"]], names=KEY)
    base = idx.to_frame(index=False)
    # B ties with C. Ascending identifier puts B in second place.
    base["score"] = np.tile([1.0, 2.0, 2.0, 3.0], len(dates))
    base["allocation_multiplier"] = 0.75
    values = np.tile([1.0, 2.0, 4.0, 3.0], len(dates))
    risk = pd.DataFrame({f: values for f in FACTORS}, index=idx)
    exits = pd.Series(idx.get_level_values(0) + pd.Timedelta(days=1), index=idx)
    return base, risk, exits, dates


def test_full_universe_ranks_top_two_original_order_and_budget():
    base, risk, exits, d = _panel()
    risk.loc[(d[-1], "B"), :] = 0
    risk.loc[(d[-1], "EXTRA"), :] = 0
    exits.loc[(d[-1], "B")] = pd.NaT
    orders, a = target_orders(base[::-1], risk[::-1], exits[::-1])
    assert set(orders) == {"P2_HALF", "P2_SKIP"}
    assert a.instrument_id.eq("B").all()
    assert a.history_n.tolist() == list(range(61))
    assert a.risk.iloc[:-1].eq(0.25).all()
    assert not a.ready.iloc[:-1].any()
    assert a.q75.iloc[:-1].isna().all()
    assert a.risk.iloc[-1] == 1.0
    assert a.q75.iloc[-1] == a.q80.iloc[-1] == 0.25
    assert a.trigger_half.sum() == a.trigger_skip.sum() == 1
    for name, frame in orders.items():
        lead = frame.loc[frame.instrument_id.eq("A")].reset_index(drop=True)
        old = base[base.instrument_id.eq("A")].reset_index(drop=True)
        pd.testing.assert_frame_equal(lead, old)
        assert set(frame.instrument_id) == {"A", "B"}
        assert frame.loc[frame.signal_date.lt(d[-1]), "allocation_multiplier"].eq(0.75).all()
        last = frame.loc[frame.signal_date.eq(d[-1])]
        assert last.instrument_id.tolist() == (["A", "B"] if name == "P2_HALF" else ["A"])
    assert orders["P2_HALF"].iloc[-1].allocation_multiplier == 0.375
    assert orders["P2_HALF"].iloc[-1].score == 2.0


def test_quantile_interpolation_ties_and_independent_rules():
    base, risk, exits, d = _panel()
    risk.loc[(d[45:-1], "B"), :] = 0
    risk.loc[(d[-1], "B"), :] = [3.0, 1.5]
    _, a = target_orders(base, risk, exits)
    last = a.iloc[-1]
    assert last.q75 == 0.4375 and last.q80 == 1
    assert last.rank_c5647e97 == 0.375 and last.rank_295ee002 == 0.75
    assert last.risk == 0.5625 and last.trigger_half and not last.trigger_skip
    assert not a.iloc[59].ready and not a.iloc[59].trigger_half
    for value, half in [(0, True), (4, False)]:
        risk.loc[(d[-1], "B"), :] = value
        if not half:
            risk.loc[(d[45], "B"), :] = 4
        _, check = target_orders(base, risk, exits)
        row = check.iloc[-1]
        assert row.trigger_half == half and not row.trigger_skip
        assert row.risk == (row.q80 if half else row.q75)


def test_missing_pairs_no_intervention_or_history_and_no_second_slot():
    base, risk, exits, d = _panel(64)
    risk.loc[(d[60], "B"), :] = [np.nan, 0]
    risk.loc[(d[61], "B"), :] = [0, np.inf]
    base = base.loc[base.signal_date.ne(d[62]) | base.instrument_id.eq("A")]
    orders, a = target_orders(base, risk, exits)
    assert a.tail(3).history_n.tolist() == [60] * 3
    assert a.tail(3).ready.tolist() == [False, False, True]
    assert not a.trigger_half.any() and not a.trigger_skip.any()
    assert d[62] not in a.signal_date.values
    for frame in orders.values():
        assert frame.allocation_multiplier.eq(0.75).all()
        assert frame[frame.signal_date.eq(d[62])].instrument_id.tolist() == ["A"]
    _, empty = target_orders(base[base.instrument_id.eq("A")], risk, exits)
    assert empty.empty
    assert all(
        x["triggered"] == 0
        for x in interception_report(empty, pd.DataFrame(columns=KEY + ["ret"]))
    )


def test_asof_maturity_cap_by_signal_and_no_future_dependence():
    base, risk, exits, d = _panel(259)
    exits.loc[(d[0], "B")] = d[-1] - pd.Timedelta(days=1)
    exits.loc[(d[-2], "B")] = d[-1]
    exits.loc[(d[-3], "B")] = pd.NaT
    risk.loc[(d[-4], "B"), :] = np.nan
    orders, a = target_orders(base, risk, exits)
    row = a.iloc[-1]
    assert row.history_n == 252
    assert row.history_start == d[3] and row.history_end == d[-5]
    assert row.latest_maturity == exits.loc[(d[-5], "B")]
    assert (a.latest_maturity.dropna() < a.loc[a.latest_maturity.notna(), "signal_date"]).all()
    # Earlier orders cannot see changed future scores, risks or unmatured exits.
    end = d[70]
    exits.loc[(d[0], "B")] = end
    exits.loc[(d[70], "B")] = pd.NaT
    risk.loc[(d[71:], "B"), :] = 0
    base.loc[base.signal_date.gt(end), "score"] *= -1
    new, changed = target_orders(base, risk, exits)
    pd.testing.assert_frame_equal(a.iloc[:71], changed.iloc[:71])
    for code, frame in orders.items():
        pd.testing.assert_frame_equal(frame.iloc[:142], new[code].iloc[:142])


def test_frozen_after_dev_and_exit_on_cutoff_included():
    d = pd.DatetimeIndex(
        [
            "2017-12-29",
            *pd.date_range("2023-01-01", periods=60, freq="3D"),
            "2023-12-28",
            "2023-12-29",
            "2024-01-02",
            "2024-03-01",
            "2026-01-01",
        ]
    )
    base, risk, exits, _ = _panel(dates=d)
    risk.loc[(d[-4:], "B"), :] = 0
    _, a = target_orders(base, risk, exits)
    assert a.iloc[-4].history_n == 60
    assert a.tail(3).history_n.eq(61).all()
    assert a.tail(3).history_end.eq(pd.Timestamp("2023-12-28")).all()
    assert a.tail(3).latest_maturity.eq(pd.Timestamp("2023-12-29")).all()
    assert a.tail(3).q80.eq(0.25).all()
    assert a.tail(3).trigger_skip.all()


def test_filled_vs_signaled_and_returns_are_original_rank2_only():
    base, risk, exits, d = _panel(
        dates=pd.DatetimeIndex(
            [
                *pd.date_range("2023-01-01", periods=60, freq="3D"),
                "2023-12-28",
                "2023-12-29",
                "2024-01-02",
                "2024-01-03",
            ]
        )
    )
    risk.loc[(d[-4:], "B"), :] = 0
    _, a = target_orders(base, risk, exits)
    trades = pd.DataFrame(
        [
            (d[0], "B", 0.3),
            (d[-4], "B", -0.05),
            (d[-3], "A", 0.99),
            (d[-2], "B", -0.10),
            (d[-1], "B", 0.03),
        ],
        columns=KEY + ["ret"],
    )
    rows = interception_report(a, trades)
    assert len(rows) == 6
    json.dumps(rows, allow_nan=False)
    by = {(x["code"], x["period"]): x for x in rows}
    for code in ("P2_HALF", "P2_SKIP"):
        full, dev, hold = [by[code, p] for p in ("full", "dev", "holdout")]
        assert (full["triggered"], full["affected_trades"], full["unfilled_triggers"]) == (
            4,
            3,
            1,
        )
        assert full["baseline_rank2_trades"] == 4 and full["other_mean_ret"] == 0.3
        assert full["mean_ret"] == pytest.approx(-0.04)
        assert full["win_rate"] == full["loss_below_5pct"] == 1 / 3
        assert dev["affected_trades"] == 1 and dev["median_ret"] == -0.05
        assert dev["win_rate"] == dev["loss_below_5pct"] == 0
        assert hold["triggered"] == 2 and hold["win_rate"] == 0.5
        assert hold["other_mean_ret"] is None
    with pytest.raises(ValueError):
        interception_report(a, pd.concat([trades, trades]))


def test_bad_keys_and_invalid_weights_rejected():
    base, risk, exits, _ = _panel(2)
    for i in range(3):
        args = [base, risk, exits]
        args[i] = pd.concat([args[i], args[i]])
        with pytest.raises(ValueError):
            target_orders(*args)
    for value in (np.nan, 0.0, 1.1):
        with pytest.raises(ValueError):
            target_orders(base.assign(allocation_multiplier=value), risk, exits)
