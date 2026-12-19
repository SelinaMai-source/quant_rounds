"""Synthetic timing, selection and multiplicity checks. No market archive required."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.round43 import auction as a


def example(n=220):
    dates = pd.bdate_range("2018-02-01", periods=n + 2)
    idx = pd.MultiIndex.from_product([dates[:n], ["A", "B"]], names=a.KEY)
    ref = idx.to_frame(index=False)
    ref["score"] = np.tile([0.91, 0.73], n)
    ref["allocation_multiplier"] = 0.75
    t = ref[a.KEY].copy()
    t[a.NEXT] = dates[1 : n + 1].repeat(2)
    t[a.PROOF] = True
    t[a.GAP] = -0.01
    t["match_trade_time"] = t[a.NEXT] + pd.Timedelta("09:25:00")
    t["first_print_time"] = t.match_trade_time
    for name in a.FIELDS:
        t[name] = np.repeat(np.linspace(0.1, 1, n), 2)
        t[name + "_available_at"] = t[a.NEXT] + pd.Timedelta("09:24:57")
    turnover = pd.Series(np.repeat(np.arange(n), 2), index=idx)
    fills = pd.DataFrame(
        {"ret": np.linspace(-0.1, 0.1, n), "hit": np.arange(n) < 187}, index=idx[1::2]
    )
    return ref, t, turnover, fills


def test_proof_missing_or_post_print_cannot_enter_decisions():
    _, t, _, _ = example()
    t[a.PROOF] = t[a.PROOF].astype("boolean")
    t.loc[0, a.PROOF] = pd.NA
    t.loc[1, a.PROOF] = False
    field = a.EFF + "_available_at"
    t.loc[2, field] = t.loc[2, "match_trade_time"]
    t.loc[3, field] = t.loc[3, "match_trade_time"] + pd.Timedelta("3s")
    t.loc[4, field] = pd.NaT
    t.loc[5, field] = t.loc[5, a.NEXT] + pd.Timedelta("09:14:59")
    t.loc[6, "first_print_time"] = t.loc[6, field]
    t.loc[7, field] = t.loc[7, a.NEXT] + pd.Timedelta("09:25:01")
    t.loc[7, ["first_print_time", "match_trade_time"]] = pd.NaT
    decision, raw = a._prepare(t.rename(columns={a.DAY: "trade_date"}))
    assert decision.iloc[:8][a.EFF].isna().all()
    assert decision.iloc[:8][a.GAP].isna().all()
    assert decision.iloc[8:][a.FIELDS].notna().all().all()
    assert raw[a.EFF].notna().all()
    with pytest.raises(ValueError, match="development"):
        a._prepare(t.assign(next1_date=a.END + pd.Timedelta(days=1)))
    with pytest.raises(ValueError, match="boolean"):
        a._prepare(t.assign(pre_match_proven="False"))
    with pytest.raises(ValueError):
        a._prepare(pd.concat([t, t]))


def test_rolling_percentile_prior_orders_ties_cap_and_warmup():
    seq = np.r_[np.arange(60.0), 59.0, 999.0, np.nan]
    p = a._percentiles(seq)
    assert np.isnan(p[:60]).all() and np.isnan(p[-1])
    assert p[60] == pytest.approx(59.5 / 60)
    assert p[61] == 1.0
    seq[30] = np.nan
    assert np.isnan(a._percentiles(seq)[60])
    assert a._percentiles(np.r_[np.arange(60), np.ones(252), 1.0])[-1] == 0.5


def test_rank_protection_missing_and_no_future_response():
    ref, t, turn, _ = example()
    t.loc[120:121, a.EFF] = -1.0
    decision, _ = a._prepare(t)
    plans = a._ticket_plans(ref, decision, turn, True)
    assert set(plans) == {a.A1, a.A2}
    for code, orders in plans.items():
        pd.testing.assert_frame_equal(orders[a.KEY + ["score"]], ref[a.KEY + ["score"]])
        pd.testing.assert_frame_equal(orders.iloc[:120], ref.iloc[:120])
        assert orders.allocation_multiplier.iloc[121] == 0.375
        assert orders.allocation_multiplier.iloc[120] == (0.75 if code == a.A1 else 0.375)
    pd.testing.assert_frame_equal(plans[a.A1].iloc[::2], ref.iloc[::2])
    t.loc[122:, a.FIELDS] *= -1
    later = a._ticket_plans(ref, a._prepare(t)[0], turn, True)
    for code, orders in plans.items():
        pd.testing.assert_frame_equal(orders.iloc[:122], later[code].iloc[:122])
    t.loc[121, a.PROOF] = False
    missing = a._ticket_plans(ref, a._prepare(t)[0], turn, True)
    assert all(orders.allocation_multiplier.iloc[121] == 0.75 for orders in missing.values())


def test_family_holm_tails_fixed_and_monotone_required():
    _, t, _, fills = example()
    p = a._holm([0.001, 0.004, 0.005, 0.35, 0.1, None])
    assert p[:-1] == pytest.approx([0.006, 0.02, 0.02, 0.7, 0.3]) and p[-1] is None
    t.loc[1, a.EFF] = np.nan
    tails, bins = a._attribution(fills, a._prepare(t)[0])
    assert len(tails) == 6 and len(bins) == 10
    assert [r["tail_size"] for r in tails] == [44] * 3 + [37] * 3
    row = next(r for r in tails if r["cohort"] == a.ALL and r["feature"] == a.EFF)
    assert row["winner_n"] == 44 and row["loser_n"] == 43
    assert row["winner_superiority"] == 1.0 and row["p_holm"] < 0.05
    assert a._eligibility(tails, bins)["eligible"]
    row["p_holm"] = 0.05
    assert not a._eligibility(tails, bins)["eligible"]
    row["p_holm"] = 0.001
    bins[2]["mean_ret"] = bins[1]["mean_ret"]
    assert not a._eligibility(tails, bins)["eligible"]
    bins[2]["mean_ret"] = None
    assert not a._eligibility(tails, bins)["eligible"]


def test_match_before_fill_counted_by_original_position(monkeypatch):
    ref, t, _, fills = example()
    half = ref.copy()
    half.loc[1:373:2, "allocation_multiplier"] *= 0.5
    raw = a._prepare(t)[1]
    tr = fills.reset_index()
    tr["entry_date"] = t.loc[1::2, a.NEXT].to_numpy()
    tr["actual_exit_date"] = tr.entry_date + pd.Timedelta(days=1)
    tr = tr.drop(columns="hit")
    seen = []

    def window(_, day, cols, **kwargs):
        seen.append(day)
        if day == a.DAY:
            assert kwargs["hi"] == a.LAST_SIGNAL
            return half[cols]
        assert day == "actual_exit_date" and (a.DAY, "<=", a.LAST_SIGNAL) in kwargs["extra"]
        return tr[cols]

    monkeypatch.setattr(a, "window", window)
    got = a._completed(ref, raw)
    pd.testing.assert_frame_equal(got, fills)
    assert seen == [a.DAY, "actual_exit_date"]
    half.loc[0, "allocation_multiplier"] *= 0.5
    with pytest.raises(ValueError, match="Invalid prior"):
        a._completed(ref, raw)


def test_posthoc_significance_never_authorizes_size_change(monkeypatch):
    ref, t, turn, fills = example()
    t[a.PROOF] = False
    memory = {}
    monkeypatch.setattr(a, "_reference", lambda _: (ref, turn))
    monkeypatch.setattr(a, "_completed", lambda *_: fills)
    monkeypatch.setattr(
        Path,
        "write_text",
        lambda self, data, **kwargs: memory.update({self.name: json.loads(data)}),
    )
    monkeypatch.setattr(a, "_table", lambda out, key, t, b: memory.update({key: (t, b)}))
    monkeypatch.setattr(a, "read", lambda path: memory[path.name])
    status = a.develop(t, Path("unused"))
    assert status[a.A1]["status"] == "FALLBACK_R7"
    assert status[a.A1]["proven_complete_rows"] == 0
    assert status[a.A2]["status"] == "STOPPED_AT_DEV"
    assert status[a.A2]["p_holm"] is None
    assert all(r["p_raw"] is None and r["p_holm"] is None for r in memory["decision"][0])
    assert a._eligibility(*memory["posthoc"])["eligible"]
    monkeypatch.setattr(
        a, "_completed", lambda *_: pytest.fail("Outcomes opened at prediction")
    )
    replay = a.orders(t, Path("unused"))
    assert list(replay) == [a.A1]
    pd.testing.assert_frame_equal(replay[a.A1], ref, check_exact=True)
