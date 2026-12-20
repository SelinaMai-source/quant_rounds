"""Synthetic trials with distinct primary, fixed, fee and reset schedules."""

import json

import numpy as np
import pandas as pd
import pytest

from core.round46 import statistics as s


def test_asymmetric_schedule_never_invents_a_shuffle_reset_or_stress():
    real = {"R46_PURE2_HF_W03", "R46_PURE2_HF_W05", "R46_RESID_OPEN_HHI", "R46_RESID_RIDGE3"}
    nulls = {f"{name}_N{i:02d}" for name in real for i in range(1, 51)}
    trials = real | nulls
    candidates = real | {"R7_REF"}
    fixed = {c + "_FIX" for c in trials}
    phases = ("stage1", "stage2")
    required = {(c, p, "S0") for c in candidates | nulls | fixed for p in phases}
    required |= {(c, p, f) for c in candidates for p in phases for f in ("S1", "S2", "S3")}
    required |= {(c, f"reset_{y}", "S0") for c in candidates for y in range(2018, 2026)}
    assert len(required) == len(list(s._requests())) == 888
    assert required == set(s._requests())
    assert set(s.TESTED) == trials
    assert set(s.FULL) == candidates


def test_permutation_holm_separates_risk_policies_and_reserves_missing_slots():
    rows = pd.DataFrame(
        [
            {"period": period, "risk": risk, "code": name, "p_perm": 0.72}
            for risk in s.RISKS
            for period in s.PERIODS
            for name in s.COUNTS
        ]
    )
    rows.loc[~rows.period.isin(s.PRIMARY), "p_perm"] = 0.0
    # The two smallest native p-values fall in different phases.
    rows.loc[0, "p_perm"] = 1 / 51
    rows.loc[4, "p_perm"] = 2 / 51
    rows.loc[1, "p_perm"] = np.nan
    rows.loc[16, "p_perm"] = 3 / 51
    adjusted = s._permutation_holm(rows)
    assert adjusted.at[0, "p_perm_holm"] == pytest.approx(8 / 51)
    assert adjusted.at[4, "p_perm_holm"] == pytest.approx(14 / 51)
    assert adjusted.at[16, "p_perm_holm"] == pytest.approx(24 / 51)
    assert pd.isna(adjusted.at[1, "p_perm_holm"]) and adjusted.at[1, "perm_holm_size"] == 8
    assert adjusted.loc[~rows.period.isin(s.PRIMARY), "p_perm_holm"].isna().all()
    with pytest.raises(ValueError, match="permutation test family"):
        s._permutation_holm(rows.iloc[1:])
    with pytest.raises(ValueError, match="permutation test family"):
        s._permutation_holm(pd.concat([rows, rows.iloc[:1]]))


def test_joint_holm_corrects_all_phase_tests_but_not_carry_slices():
    rows = pd.DataFrame(
        [
            {"code": code, "period": period, "p_raw": 0.6, "p_sharpe": 0.72}
            for code in s.NATIVE
            for period in s.PERIODS
        ]
    )
    rows.loc[~rows.period.isin(s.PRIMARY) | rows.code.eq(s.REF), "p_raw"] = 0.0
    first = rows.code.eq("R46_PURE2_HF_W03") & rows.period.eq("stage2")
    next_one = rows.code.eq("R46_RESID_RIDGE3_N50") & rows.period.eq("stage1")
    rows.loc[first, ["p_raw", "p_sharpe"]] = [0.0001, 1 / 5001]
    rows.loc[next_one, "p_raw"] = 0.0005
    adjusted = s._adjust(rows)
    point = adjusted.loc[first].iloc[0]
    assert point.p_holm == pytest.approx(408 * 0.0001)
    assert point.p_holm_padded == pytest.approx(1012 * 0.0001)
    assert point.p_sharpe_holm == pytest.approx(408 / 5001)
    assert point.p_sharpe_holm_padded == pytest.approx(1012 / 5001)
    assert adjusted.loc[next_one, "p_holm"].item() == pytest.approx(407 * 0.0005)
    assert adjusted.p_holm.notna().sum() == 408
    with pytest.raises(ValueError, match="trial family"):
        s._adjust(rows.loc[~next_one])


def _account(days, returns):
    nav = s.prior.INITIAL * np.cumprod(1 + np.asarray(returns))
    daily = nav / np.r_[s.prior.INITIAL, nav[:-1]] - 1
    return pd.DataFrame(
        {
            "trade_date": days,
            "total_asset": nav,
            "daily_return": daily,
            "trades": (daily != 0).astype(int),
            "wins": (daily > 0).astype(int),
        }
    )


def test_invalid_books_cannot_enter_inference(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Missing daily"):
        s._accounts(tmp_path)
    days = pd.to_datetime([f"{year}-01-02" for year in s.YEARS])
    book = _account(days, np.zeros(len(days)))
    monkeypatch.setattr(s, "_read_day", lambda path: book if path.stem == s.REF else book.iloc[1:])
    with pytest.raises(ValueError, match="calendar"):
        s._accounts(tmp_path)
    book.loc[1, "daily_return"] = 0.02
    with pytest.raises(AssertionError):
        s._accounts(tmp_path)


def test_full_synthetic_inference_with_cash_resets_and_null_replays(tmp_path, monkeypatch):
    rng = np.random.default_rng(46013)
    dates = {f"reset_{y}": pd.bdate_range(f"{y}-01-02", periods=16) for y in s.YEARS}
    dates["stage1"] = pd.DatetimeIndex(np.concatenate(list(dates.values())))
    dates["stage2"] = pd.bdate_range(end="2026-07-24", periods=49)
    base = {k: rng.normal(0.0003, 0.009, len(days)) for k, days in dates.items()}
    seen = set()

    def synthetic(path):
        stage, fee = path.parts[-3:-1]
        code = path.stem
        assert path.parent.parent.parent == tmp_path / "private" / "accounts" / "daily"
        assert (code, stage, fee) not in seen
        seen.add((code, stage, fee))
        drift = 0.0005 if code in s.COUNTS else 0.0
        if code.endswith("_FIX"):
            drift = -0.0003 if code[:-4] in s.COUNTS else 0.0
        returns = base[stage] + drift - int(fee[-1]) * 0.00001
        returns[0] = 0.0
        return _account(dates[stage], returns)

    monkeypatch.setattr(s, "_read_day", synthetic)
    tables = s.run(tmp_path)
    assert len(seen) == 888
    assert all((tmp_path / (name + ".csv")).is_file() for name in tables)
    method = json.loads((tmp_path / "stats_method.json").read_text())
    assert method["sampling"]["seed"] == 44017
    assert method["sampling"]["draws"] == 5000 and method["sampling"]["sessions"] == 20
    assert method["family_size"] == 204 and method["family_size_padded"] == 506
    assert method["holm_size_padded_each_endpoint"] == 1012
    assert method["minimum_p_perm_holm"] == pytest.approx(8 / 51)
    metrics = tables["metrics"]
    assert len(metrics) == 4 * (409 + 5 * 3)
    assert len(tables["yearly"]) == 9 * (409 + 5 * 3)
    assert len(tables["resets"]) == 9 * 5
    assert set(tables["resets"].code) == set(s.FULL)
    assert set(metrics.loc[metrics.fee.ne("S0"), "code"]) == set(s.FULL)
    unavailable = metrics.loc[~metrics.code.isin(s.FULL)]
    assert unavailable[["reset_wins", "reset_losses", "reset_ties"]].isna().all().all()
    assert len(tables["permutation_yearly"]) == 9 * 4 * 2
    paired = tables["paired"].set_index(["code", "period"])
    assert len(paired) == 4 * 205
    point = paired.loc["R46_PURE2_HF_W05", "stage1"]
    assert point.reset_wins == 8 and point.dsr_trials == 204 and point.dsr_trials_padded == 506
    assert point.dsr >= point.dsr_padded
    assert point.delta_sharpe_low > 0 and point.draws == 5000
    assert pd.isna(paired.loc[("R46_RESID_RIDGE3_N50", "stage1"), "reset_ties"])
    assert paired.loc[("R46_RESID_OPEN_HHI_N01", "stage2"), "p_sharpe_holm"] == 1.0
    holdout = paired.loc["R7_REF", "holdout"]
    before = base["stage1"][: 16 * 6].copy()
    before[0] = 0.0
    assert holdout.start_nav == pytest.approx(s.prior.INITIAL * np.prod(1 + before))
    assert holdout.net_return == pytest.approx(np.prod(1 + base["stage1"][16 * 6 :]) - 1)
    assert np.isnan(holdout.p_holm)
    perm = tables["permutation"].set_index(["code", "period", "risk"])
    assert len(perm) == 4 * 4 * 2
    assert perm.loc[("R46_RESID_OPEN_HHI", "stage2", "native"), "p_perm"] == 1 / 51
    assert perm.loc[("R46_PURE2_HF_W03", "stage2", "native"), "p_perm_holm"] == 8 / 51
    assert perm.loc[("R46_PURE2_HF_W05", "stage1", "fixed"), "rank"] == 51
    assert perm.loc[("R46_RESID_RIDGE3", "stage1", "fixed"), "p_perm_holm"] == 1.0
    paths = tables["counterfactual"]
    assert len(paths) == 204 * 13
    np.testing.assert_allclose(
        paths.fixed_minus_ref + paths.native_minus_fixed, paths.native_minus_ref, atol=1.0e-14
    )
    with pytest.raises(ValueError, match="Incomplete"):
        s._controls(metrics.iloc[1:], "period")
