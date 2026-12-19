"""Artificial long-sleeve ranks, market marks and bounded-read checks."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.round43 import buffer as b


def market(n=110, days=35):
    def block(value):
        return np.full((days, n), value, dtype=bool if isinstance(value, bool) else float)

    return b.Market(
        pd.bdate_range("2022-12-14", periods=days),
        pd.Index([f"A{i:04}" for i in range(n)]),
        block(10),
        block(10),
        block(1),
        block(11),
        block(9),
        block(False),
        block(True),
        np.full(n, days),
    )


def factors(m):
    idx = pd.MultiIndex.from_product([m.dates, m.symbols], names=["signal_date", b.ID])
    v = np.tile(np.arange(len(m.symbols), dtype=float), len(m.dates))
    return pd.DataFrame({f"{i:064x}": v for i in range(b.COUNT)}, index=idx)


def ordering(m, ordered):
    keys = tuple(ordered)
    ordinals = np.zeros(len(m.symbols), dtype=int)
    ordinals[list(keys)] = np.arange(1, len(keys) + 1)
    return b.Ranking(keys[: b.SIZE], ordinals)


def rotations(m):
    n = len(m.symbols)
    return {1: ordering(m, range(n)), 11: ordering(m, reversed(range(n)))}


def test_close_ranks_complete_common_support_and_fixed_interval():
    m = market()
    x = factors(m)
    m.eligible[0, 109] = False
    x.iloc[108, 0] = np.nan
    x.iloc[107, 1] = np.inf
    x.iloc[106, 2] = -np.inf
    signals, info = b.rankings(m, x, "S0", b.DEV_CUT)
    assert tuple(signals) == (1, 11, 21, 31)
    assert signals[1].top == tuple(range(105, 55, -1))
    assert not signals[1].ordinal[106:].any()
    assert info["complete"] == 436
    x.iloc[:, :] = 1
    assert b.rankings(m, x, "S0", b.DEV_CUT)[0][1].top == tuple(range(50))
    x = x.drop(index=(m.dates[0], m.symbols[3]))
    assert b.rankings(m, x, "S0", b.DEV_CUT)[1]["missing_rows"] == 1


def test_signal_calendar_key_and_factor_integrity():
    m = market()
    x = factors(m)
    with pytest.raises(ValueError, match="calendar"):
        b.rankings(m, x.iloc[110:], "S0", b.DEV_CUT)
    with pytest.raises(ValueError, match="Repeated symbol"):
        b.rankings(m, pd.concat([x.iloc[:1], x]), "S0", b.DEV_CUT)
    with pytest.raises(ValueError, match="Incomplete"):
        b.rankings(m, x.iloc[:, :12], "S0", b.DEV_CUT)


def test_buffer_boundary_prioritizes_pending_then_ineligible_and_worst():
    m = market()
    pos = {i: b.Position(1, 10, 10) for i in (1, 2, 79, 80, 82, 84, 86, 88, 109)}
    pos[1].pending = 1
    # 79 ranks 80 and 80 ranks 81. 109 is ineligible.
    ranks = ordering(m, range(109))
    exits, fresh = b.rebalance(ranks, pos)
    assert exits == (1, 109, 88, 86, 84)
    assert len(fresh) == 46 and not (set(fresh) & pos.keys())
    subset = {j: pos[j] for j in [79, 80]}
    assert b.rebalance(ranks, subset)[0] == (80,)


def test_retained_names_never_resize_even_after_price_changes():
    m = market(n=2)
    m.opening[2:, 0] = m.closing[2:, 0] = 12
    m.upper[2:, 0] = 13
    r = ordering(m, [0, 1])
    nav, trades, detail, trace = b.simulate(m, {1: r, 11: r, 21: r}, "S0")
    assert trades.empty and trace[11] == trace[21] == ((), ())
    assert nav.iloc[1].buy_notional == 12000 and nav.iloc[2:].buy_notional.eq(0).all()
    assert detail["terminal_market_value"] == pytest.approx(13200)
    assert detail["gross_pnl"] == pytest.approx(1200)
    assert detail["net_pnl"] == pytest.approx(1188)


def test_drop_cap_no_backfill_and_first_available_deferred_sale():
    m = market()
    m.paused[11, 0] = True
    m.opening[12, 0] = 9
    m.opening[11, 109] = 11
    nav, t, detail, trace = b.simulate(m, rotations(m), "S0")
    assert trace[11] == (tuple(range(5)), tuple(range(109, 104, -1)))
    assert detail["events"]["unfilled_due_to_locked_slots"] == 1
    assert detail["events"]["limit_up_buys"] == 1
    assert detail["events"]["deferred_unavailable_sells"] == 1
    assert detail["events"]["deferred_limit_down_sells"] == 1
    assert detail["events"]["buys"] == 53 and detail["terminal_positions"] == 48
    assert detail["max_names"] == 50 and detail["minimum_cash"] >= 0
    assert detail["max_exit_intents"] == 5 and detail["stale_position_days"] == 1
    assert list(t.actual_exit_date) == [m.dates[11]] * 4 + [m.dates[13]]
    assert np.allclose(t.ret, 0.999 / 1.001 - 1)
    assert nav.buy_notional.iloc[12:].eq(0).all()


def test_pending_sales_still_consume_slots_at_next_rebalance():
    m = market()
    m.paused[11:, :5] = True
    signals = rotations(m)
    signals[21] = signals[11]
    nav, trades, detail, trace = b.simulate(m, signals, "S0")
    assert trace[21] == trace[11]
    assert trades.empty and not nav.buy_notional.iloc[2:].any()
    assert detail["terminal_deferred_sells"] == detail["terminal_stale_names"] == 5
    assert detail["terminal_stale_market_value"] == pytest.approx(30000 / 1.001)


def test_cost_scaled_orders_gross_attribution_and_turnover():
    m = market()
    nav, trades, d, _ = b.simulate(m, rotations(m), "S0")
    assert len(trades) == 5 and d["minimum_cash"] >= 0
    assert nav.buy_notional.iloc[1] == pytest.approx(b.CAPITAL / 1.001)
    assert nav.sell_notional.iloc[11] == pytest.approx(30000 / 1.001)
    assert d["fees"] == pytest.approx(0.001 * (d["buy_notional"] + d["sell_notional"]))
    assert d["net_pnl"] == pytest.approx(-d["fees"])
    assert np.allclose(nav.gross_pnl, 0, atol=1e-7)
    assert d["accounting_max_abs_error"] < 1e-5
    expected = (1 / 1.001 + 0.1 * (1 + 0.999 / 1.001)) * 126 / (len(nav) - 1)
    assert d["annualized_turnover"] == pytest.approx(expected)


@pytest.mark.parametrize(
    "mode,cost", [("S0", 6), ("S1", 12), ("S2", 18), ("S3", 6), ("S4", 3), ("S5", 0)]
)
def test_gap_and_cost_stress_never_consults_open_day_close_for_size(mode, cost):
    m = market(n=1)
    m.opening[1, 0] = 10.95
    m.closing[1, 0] = 12
    m.eligible[1, 0] = False
    nav, _, details, _ = b.simulate(m, {1: ordering(m, [0])}, mode)
    assert details["fees"] == pytest.approx(cost)
    assert nav.buy_notional.iloc[1] == pytest.approx(
        3000 if mode == "S4" else 0 if mode == "S5" else 6000
    )


def test_split_and_delisting_as_of_its_own_date_only():
    m = market(n=1)
    m.opening[2:, 0] = m.closing[2:, 0] = 5
    m.adj[2:, 0] = 2
    m.paused[5:, 0] = True
    m.delisted[0] = 9
    nav, t, info, _ = b.simulate(m, {1: ordering(m, [0])}, "S0")
    assert nav.total_asset.iloc[1:9].eq(b.CAPITAL - 6).all()
    assert nav.total_asset.iloc[9:].eq(b.CAPITAL - 6006).all()
    assert info["delisting_mark_lost"] == 6000
    assert t.actual_exit_date.tolist() == [m.dates[9]] and t.ret.iloc[0] == -1


def test_perturbation_is_nonvacuous_and_detects_prefix_corruption():
    m = market()
    x = factors(m)
    base = b.simulate(m, b.rankings(m, x, "S0", b.DEV_CUT)[0], "S0")
    perturbed = b.simulate(m, b.rankings(m, x, "FUTURE", b.DEV_CUT)[0], "S0")

    def audit():
        return b.check_perturbation(m, b.DEV_CUT, base[0], base[3], perturbed[0], perturbed[3])

    assert audit()["passed"] and audit()["later_order_dates_changed"] > 0
    assert x.iloc[-1, 0] == 109
    perturbed[3][1] = ((), ())
    with pytest.raises(ValueError, match="Earlier selections"):
        audit()


def test_all_missing_signals_cash_and_no_claim_about_perturbation():
    m = market()
    x = factors(m)
    x.iloc[:, :] = np.nan
    nav, t, d, trace = b.simulate(m, b.rankings(m, x, "S0", b.DEV_CUT)[0], "S0")
    assert nav.total_asset.eq(b.CAPITAL).all() and t.empty and d["fees"] == 0
    assert not b.check_perturbation(m, b.DEV_CUT, nav, trace, nav, trace)["passed"]


def test_annual_and_reference_predicates_apply_before_read(monkeypatch):
    calls = []

    class Table:
        def to_pandas(self, **kwargs):
            return pd.DataFrame({b.DAY: [b.DEV_END]})

    def fake_read(files, **kwargs):
        calls.append((files, kwargs["filters"]))
        return Table()

    monkeypatch.setattr(Path, "glob", lambda self, pattern: [self / "part.parquet"])
    monkeypatch.setattr(b.pq, "read_table", fake_read)
    root = Path("synthetic")
    b._year(root, "daily_raw", [b.ID], 2023, b.DEV_END)
    b._reference(root, "special_treatment", [b.ID], ["known_at", "effective_from"], b.DEV_END)
    with pytest.raises(ValueError, match="Outside release"):
        b._year(root, "daily_raw", [b.ID], 2024, b.DEV_END)
    assert len(calls) == 2 and len(calls[0][0]) == 12
    assert all("year=2023" in str(p) for p in calls[0][0])
    assert calls[0][1][-1] == (b.DAY, "<=", b.DEV_END.date())
    assert calls[1][1] == [(c, "<=", b.DEV_END.date()) for c in ("known_at", "effective_from")]


def test_in_memory_output_schema_shuffling_and_all_controls(monkeypatch):
    m = market()
    m.dates = pd.DatetimeIndex([b.FIRST, *m.dates[1:-1], b.DEV_END])
    x = factors(m)

    def shuffled():
        return b.rankings(m, x, "SHUFFLE", b.DEV_CUT)[0][1].top

    assert shuffled() == shuffled() and shuffled() != tuple(range(109, 59, -1))
    saved = {}

    def load(end):
        assert end == b.DEV_END
        return m

    def capture(df, path, index):
        assert index is False
        saved[path] = df

    with monkeypatch.context() as mp:
        mp.setattr(b, "load_market", load)
        mp.setattr(pd.DataFrame, "to_parquet", capture)
        mp.setattr(Path, "read_bytes", lambda self: b"ledger")
        mp.setattr(Path, "mkdir", lambda self, **kwargs: None)
        report = b.run(x, Path("synthetic"), b.DEV_END, b.SCENARIOS + b.CONTROLS)
    json.dumps(report, allow_nan=False)
    assert len(saved) == 18
    assert {tuple(df.columns) for df in saved.values()} == {
        (
            "trade_date",
            "total_asset",
            "market_value",
            "buy_notional",
            "sell_notional",
            "fees",
            "gross_pnl",
        ),
        ("actual_exit_date", "ret"),
    }
    assert (
        report["future"]["passed"] and report["scenarios"]["ALLNAN"]["final_asset"] == b.CAPITAL
    )
    assert report["scenarios"]["S3"] == report["scenarios"]["S0"]
