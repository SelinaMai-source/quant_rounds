"""Synthetic checks for development-only statistics and receipt validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.round41 import stats as st


def records():
    return [
        {
            "code": code,
            "scenario": scenario,
            "trades": 1501,
            "terminal_positions": 3,
            "last_exit": str(st.END.date()),
            "last_nav": str(st.END.date()),
            "accounting_verified": True,
            "sell_tax_bps": 5,
            "extra_bps": {"S1": 10, "S2": 20}.get(scenario, 0),
            **st.REFERENCE_HASHES,
        }
        for code in st.CODES
        for scenario in st.SCENARIOS
    ]


def test_receipts_reject_missing_and_tampered():
    items = records()
    anchor = items[0].copy()
    assert len(st.verify_receipts(items, anchor)) == 30
    with pytest.raises(ValueError, match="Incomplete account"):
        st.verify_receipts(items[:-1], anchor)
    items[2]["extra_bps"] = 10
    with pytest.raises(ValueError, match="fee mismatch"):
        st.verify_receipts(items, anchor)
    items = records()
    items[0]["nav_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="reference changed"):
        st.verify_receipts(items, items[0])


def test_slippage_must_not_change_orders():
    items = records()
    items[1]["orders_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="Slippage"):
        st.verify_receipts(items, items[0])


def test_marked_equity_with_open_positions_and_annual_boundary():
    dates = pd.to_datetime(
        ["2018-01-02", "2018-12-28", "2019-01-02", "2019-01-03", "2019-01-04"]
    )
    nav = pd.Series([300000.0, 330000.0, 310000.0, 300000.0, 297000.0], index=dates)
    result, annual, r = st.describe(nav, pd.Series([0.1, -0.1, 0.0]), 3)
    assert len(r) == 4 and result["terminal_positions"] == 3
    assert result["completed_trades"] == 3 and result["trade_win_rate"] == pytest.approx(1 / 3)
    assert result["total_return"] == pytest.approx(-0.01)
    assert result["max_drawdown"] == pytest.approx(-0.10)
    assert annual[2018] == pytest.approx(0.10) and annual[2019] == pytest.approx(-0.10)
    assert r.iloc[1] == pytest.approx(310 / 330 - 1)


def test_deflation_nonannualized_and_no_missing_designs():
    x = np.random.default_rng(18).normal(0.0003, 0.01, size=(500, 5))
    frame = pd.DataFrame(x, columns=st.CODES)
    result = st.deflated(frame)
    expected = x.mean(axis=0) / x.std(axis=0, ddof=1)
    np.testing.assert_allclose(result.daily_sr, expected)
    np.testing.assert_allclose(result.cross_design_variance, expected.var(ddof=1))
    assert (result.dsr_5 >= result.dsr_188).all()
    with pytest.raises(ValueError, match="Incomplete DSR"):
        st.deflated(frame.iloc[:, :4])
    frame.iloc[:, 0] = 0.0
    with pytest.raises(ValueError, match="Undefined account"):
        st.deflated(frame)


def test_annual_wins_and_scenario_pairing():
    dates = pd.bdate_range(st.START, st.END)
    r = np.random.default_rng(9).normal(0.0003, 0.006, len(dates))
    r[0] = 0.0
    realized = pd.Series([0.1, 0.2, -0.2])
    books = {}
    for i, code in enumerate(st.CODES):
        for j, scenario in enumerate(st.SCENARIOS):
            x = r.copy()
            x[dates.year > 2019] += i * 0.00002
            x[1:] += j * 0.0003
            nav = pd.Series(300000.0 * np.cumprod(1 + x), index=dates)
            books[code, scenario] = (nav, realized, 1)
    tables = st.summarize(books)
    obs = tables["metrics"].set_index(["code", "scenario"])
    assert len(obs) == 30
    assert obs.at[(st.REF, "S0"), "winning_years"] == 0
    assert obs.at[("P2_COND", "S0"), "winning_years"] == 4
    assert obs.at[(st.REF, "S2"), "delta_sharpe"] == 0
    assert obs.at[("P2_COND", "S1"), "delta_cagr"] == pytest.approx(
        obs.at[("P2_COND", "S1"), "cagr"] - obs.at[(st.REF, "S1"), "cagr"]
    )
    boot = tables["paired"].set_index("code")
    assert boot.at[st.REF, "sharpe_delta_high"] == boot.at[st.REF, "sharpe_delta_low"] == 0
    assert boot.seed.eq(41017).all() and boot.block.eq(20).all() and boot.draws.eq(5000).all()


def test_empty_or_impossible_sample_rejected():
    dates = pd.bdate_range(st.START, periods=10)
    nav = pd.Series(np.linspace(300000.0, 330000.0, len(dates)), index=dates)
    with pytest.raises(ValueError, match="realized-trade"):
        st.describe(nav, pd.Series([], dtype=float), 1)
    nav.iloc[1] = np.nan
    with pytest.raises(ValueError, match="Invalid account"):
        st.describe(nav, pd.Series([0.3]), 1)


def test_date_predicates_submitted_before_materialization(monkeypatch):
    from types import SimpleNamespace

    seen = {}
    frame = pd.DataFrame({"signal_date": [st.LAST_SIGNAL], "actual_exit_date": [st.END]})

    def fake_read(_path, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(to_pandas=lambda: frame)

    monkeypatch.setattr(st.pq, "read_table", fake_read)
    monkeypatch.setattr(
        st.pq, "ParquetFile", lambda _: SimpleNamespace(metadata=SimpleNamespace(num_rows=2))
    )
    with pytest.raises(ValueError, match="out-of-window"):
        st.bounded("ignored", list(frame), list(frame))
    assert seen["filters"] == [
        ("signal_date", ">=", st.START),
        ("signal_date", "<=", st.LAST_SIGNAL),
        ("actual_exit_date", ">=", st.START),
        ("actual_exit_date", "<=", st.END),
    ]
    assert seen["columns"] == list(frame)
