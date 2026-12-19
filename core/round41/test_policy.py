"""Boundary tests for rules, chronology, reference identity and sealed decisions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.round40.contract import digest, read

from .development import DAY, END, KEY, OUT, market_state, window
from .experiment import adjust, policy, rolling_percentile
from .forensics import holm, tail_groups
from .gate import qualifies


def fixture(n=90):
    dates = pd.bdate_range("2018-01-02", periods=n)
    return pd.DataFrame(
        {
            DAY: dates,
            "actual_exit_date": dates + pd.offsets.BDay(1),
            "history_n": np.maximum(0, np.arange(n) - 1),
            "risk": np.linspace(0, 1, n),
            "trigger_half": True,
            "d1_open_gap": 0.04,
            "ind_seal_time_rank": 0.5,
            "ind_d1_gap_excess": 0.01,
            "chip_overhang_60d": 0.25,
            "recent_high_turnover_net": -0.01,
        }
    )


def test_strict_conditional_intervention():
    f = fixture()
    f.loc[0, "d1_open_gap"] = 0.07
    f.loc[1, "ind_seal_time_rank"] = 0.6
    f.loc[1, "ind_d1_gap_excess"] = 0.0
    f.loc[2, "ind_seal_time_rank"] = 0.6
    f.loc[2, "chip_overhang_60d"] = 0.55
    f.loc[3, "ind_d1_gap_excess"] = -0.03
    f.loc[4, "trigger_half"] = False
    f.loc[4, "d1_open_gap"] = 0.09
    f.loc[5, "ind_seal_time_rank"] = 0.9
    f.loc[5, "ind_d1_gap_excess"] = np.nan
    f.loc[5, "d1_open_gap"] = -0.001
    assert policy(f).P2_COND.iloc[:6].tolist() == [0.5, 0.5, 0.5, 1.0, 1.0, 0.5]


def test_warmup_regime_and_smooth_interpolation():
    x = fixture()
    x.loc[63, "recent_high_turnover_net"] = 0.0
    x.loc[64, "recent_high_turnover_net"] = np.nan
    x.loc[65, "risk"] = 0.875 * x.loc[63, "risk"]
    z = policy(x)
    assert z.P2_SMOOTH.iloc[:61].eq(1.0).all()
    assert z.P2_SMOOTH.iat[61] == pytest.approx(0.30)
    assert z.P2_SMOOTH.iloc[63:65].eq(1.0).all()
    assert z.P2_SMOOTH.iat[65] == pytest.approx(0.65)
    assert z.P2_SMOOTH.between(0.3, 1).all()


def test_tie_and_future_perturbation():
    x = fixture()
    x["risk"] = 0.64
    before = policy(x)
    assert before.percentile.iat[-1] == pytest.approx(0.5)
    x.loc[75:, "risk"] = 0.1
    x.loc[75:, "d1_open_gap"] = 0.2
    x.loc[75:, "recent_high_turnover_net"] = 1
    pd.testing.assert_frame_equal(before.iloc[:75], policy(x).iloc[:75], check_exact=True)
    x.loc[64, "history_n"] = 999
    with pytest.raises(ValueError):
        rolling_percentile(x)


def test_today_outcome_not_seen_and_prior_20_sessions_only():
    days = pd.bdate_range("2019-01-01", periods=35)
    d = pd.DataFrame(
        {
            DAY: days,
            "instrument_id": "A",
            "actual_exit_date": days + pd.offsets.BDay(1),
            "g0_turnover": 1.0,
            "label_exit_rule_net": 0.01,
        }
    ).set_index(KEY)
    d.iloc[21, d.columns.get_loc("label_exit_rule_net")] = -0.1
    state = market_state(d, days)
    assert state.recent_loss_rate.iloc[22] == 0.0
    assert state.recent_loss_rate.iloc[23] == pytest.approx(0.05)
    assert state.recent_high_turnover_net.iloc[22] == pytest.approx(0.01)
    assert state.recent_high_turnover_net.iloc[23] == pytest.approx((19 * 0.01 - 0.1) / 20)
    assert state.recent_loss_rate.iloc[:20].isna().all()


def test_no_reserve_or_leader_change():
    d = pd.DataFrame(
        {
            DAY: [pd.Timestamp("2022-03-01")] * 3,
            "instrument_id": ["A", "B", "C"],
            "score": [6.0, 2.0, 1.0],
            "allocation_multiplier": 0.75,
        }
    )
    w = pd.Series([0.30], index=pd.MultiIndex.from_frame(d.loc[[1], KEY]))
    got = adjust(d, w)
    assert list(got.instrument_id) == ["A", "B"]
    np.testing.assert_allclose(got.allocation_multiplier, [0.75, 0.225])
    w.index = pd.MultiIndex.from_frame(d.loc[[0], KEY])
    with pytest.raises(ValueError):
        adjust(d, w)


def test_two_gates_both_required():
    assert qualifies(4, -0.0001)
    assert not qualifies(3, -0.10)
    assert not qualifies(6, 0.0)
    assert not qualifies(6, np.nan)
    with pytest.raises(ValueError):
        window(None, DAY, None, hi=END + pd.Timedelta(days=1))


def test_bookends_and_family_adjustment():
    x = fixture(187).assign(instrument_id="A", ret=np.arange(187))
    s = tail_groups(x)
    assert s.bucket.value_counts().to_dict() == {"middle": 111, "top": 38, "bottom": 38}
    np.testing.assert_allclose(holm(pd.Series([0.05, 0.01, 0.04])), [0.08, 0.03, 0.08])


def test_registered_evidence_only_authorizes_one_candidate():
    g = read(OUT / "development_gate.json")
    lock = read(OUT / "acceptance_lock.json")
    assert all(digest(OUT.parents[1] / p) == v for p, v in g["inputs"].items())
    assert lock["development_gate_sha256"] == digest(OUT / "development_gate.json")
    assert lock["allowed"] == ["R7_REF", *g["eligible"]] == ["R7_REF", "P2_SMOOTH"]
    for row in g["policy_results"]:
        assert row["passes"] == qualifies(row["winning_years"], row["mean_ret"])


def test_frozen_control_and_terminal_checks():
    lock = read(OUT / "forward_lock.json")
    assert digest(OUT.parents[1] / lock["rule"]) == lock["rule_sha256"]
    d = read(OUT / "decision.json")
    assert all(digest(OUT / f) == sha for f, sha in d["evidence_sha256"].items())
    assert not d["AUTO_PROMOTE"] and not d["PRODUCTION_CONFIG_CHANGED"]
    assert d["decision"] == read(OUT / "acceptance_gates.json")["decision"]
    assert d["same_filled_names_dates_prices"] and d["unchanged_rank1_targets"]
    fills = pd.read_csv(OUT / "matched_fills.csv")
    full = fills.loc[fills.period_by_order.eq("full")]
    assert full.fills.sum() == 2158
    assert full.net_pnl_difference.sum() == pytest.approx(d["terminal_nav_gain"], abs=1e-5)


def test_development_and_later_reports_meet_at_the_same_nav():
    original = pd.read_csv(OUT / "metrics.csv").query("scenario=='S0'").set_index("code")
    accepted = pd.read_csv(OUT / "acceptance_metrics.csv")
    assert set(accepted.code) == {"R7_REF", "P2_SMOOTH"}
    assert len(accepted) == 36
    for c in accepted.code.unique():
        p = accepted.loc[(accepted.code == c) & (accepted.scenario == "S0")].set_index("period")
        assert (
            p.at["holdout", "nav_start"] == p.at["dev", "nav_end"] == original.at[c, "nav_end"]
        )
        assert (
            p.at["full", "completed_trades"]
            == p.at["dev", "completed_trades"] + p.at["holdout", "completed_trades"]
        )
