"""Synthetic checks for the paired family and the two policy-specific randomizations."""

import json

import numpy as np
import pandas as pd
import pytest

from core.round45 import statistics as s


def test_permutation_ties_quartiles_and_missing_values():
    draws = [1, 2, 2, 3, 4]
    row = s._null_summary(2, draws)
    assert row["rank"] == 5 and row["percentile"] == 20
    assert row["n_equal"] == row["n_greater"] == 2
    assert row["p_perm"] == pytest.approx(5 / 6)
    assert [row[k] for k in ("q25", "median", "q75", "iqr")] == [2, 2, 3, 1]
    best = s._null_summary(2, np.ones(50))
    assert best["rank"] == 1 and best["p_perm"] == 1 / 51 and best["percentile"] == 100
    assert s._null_summary(1, np.ones(10))["p_perm"] == 1.
    missing = s._null_summary(1, [0., np.nan])
    assert missing["n_null"] == 2 and missing["n_valid"] == 1
    assert missing["status"] == "UNDEFINED_SHARPE" and np.isnan(missing["p_perm"])
    with pytest.raises(ValueError):
        s._null_summary(1, [])


def test_joint_holm_excludes_slices_uses_separate_endpoints_and_pads():
    table = pd.DataFrame([
        {"code": code, "period": period, "p_raw": .6, "p_sharpe": .7}
        for code in s.NATIVE for period in s.PERIODS
    ])
    table.loc[table.period.isin(["dev", "holdout"]), "p_raw"] = 0.
    table.loc[table.code == s.REF, "p_raw"] = 0.
    row = (table.code == "R45_HF_W05") & (table.period == "stage2")
    table.loc[row, ["p_raw", "p_sharpe"]] = [.0001, .0002]
    other = (table.code == "RESID_LINEAR_N50") & (table.period == "stage1")
    table.loc[other, "p_raw"] = .0004
    results = s._adjust(table)
    point = results.loc[row].iloc[0]
    assert point.p_holm == pytest.approx(146 * .0001)
    assert point.p_holm_padded == pytest.approx(604 * .0001)
    assert point.p_sharpe_holm == pytest.approx(146 * .0002)
    assert point.p_sharpe_holm_padded == pytest.approx(604 * .0002)
    assert results.loc[other, "p_holm"].item() == pytest.approx(145 * .0004)
    assert results.p_holm.notna().sum() == 146
    with pytest.raises(ValueError, match="family"):
        s._adjust(table.loc[~other])
    with pytest.raises(ValueError, match="family"):
        s._adjust(pd.concat([table, table.loc[row]]))


def _day(days, returns):
    nav = s.prior.INITIAL * np.cumprod(1 + np.asarray(returns))
    daily = nav / np.r_[s.prior.INITIAL, nav[:-1]] - 1
    return pd.DataFrame({
        "trade_date": days, "total_asset": nav, "daily_return": daily,
        "trades": (daily != 0).astype(int), "wins": (daily > 0).astype(int),
    })


def test_accounts_reject_missing_corrupt_and_unpaired_days(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Missing daily"):
        s._accounts(tmp_path)
    dates = pd.to_datetime([f"{y}-01-02" for y in s.YEARS])
    book = _day(dates, [0., *([.01] * 7)])
    path = tmp_path / "stage1" / "S0" / "R7_REF.parquet"
    path.parent.mkdir(parents=True)
    book.to_parquet(path, index=False)
    pd.testing.assert_frame_equal(s._read_day(path), book)
    book.loc[2, "daily_return"] = 0.
    book.to_parquet(path, index=False)
    with pytest.raises(AssertionError):
        s._accounts(tmp_path)
    monkeypatch.setattr(s, "_read_day", lambda p: _day(dates, [0.] * 8) if p == path
                        else _day(dates[:-1], [0.] * 7))
    with pytest.raises(ValueError, match="calendar"):
        s._accounts(tmp_path)


def test_synthetic_full_registry_and_fixed_path_reconciliation(tmp_path, monkeypatch):
    rng = np.random.default_rng(218)
    dates = {f"reset_{y}": pd.bdate_range(f"{y}-01-02", periods=16) for y in s.YEARS}
    dates["stage1"] = pd.DatetimeIndex(np.concatenate(list(dates.values())))
    dates["stage2"] = pd.bdate_range(end="2026-07-24", periods=49)
    base = {k: rng.normal(.0003, .009, len(d)) for k, d in dates.items()}
    seen = set()

    def synthetic(path):
        stage, fee = path.parts[-3:-1]
        code = path.stem
        assert path.parent.parent.parent == tmp_path / "private" / "accounts" / "daily"
        assert (code, stage, fee) not in seen
        seen.add((code, stage, fee))
        drift = .0005 if code in s.COUNTS else 0.
        if code.endswith("_FIX"):
            drift = -.0003 if code[:-4] in s.COUNTS else 0.
        returns = base[stage] + drift - int(fee[-1]) * .00001
        returns[0] = 0.
        return _day(dates[stage], returns)

    monkeypatch.setattr(s, "_read_day", synthetic)
    tables = s.run(tmp_path)
    assert len(seen) == 1330
    assert all((tmp_path / (name + ".csv")).is_file() for name in tables)
    method = json.loads((tmp_path / "stats_method.json").read_text())
    assert method["sampling"]["seed"] == 44017
    assert method["sampling"]["draws"] == 5000 and method["sampling"]["sessions"] == 20
    assert method["family_size"] == 73 and method["family_size_padded"] == 302
    assert method["holm_size_padded_each_endpoint"] == 604
    assert len(tables["metrics"]) == 4 * (74 * 4 + 73)
    assert len(tables["yearly"]) == 9 * (74 * 4 + 73)
    assert len(tables["resets"]) == 9 * 74
    assert len(tables["permutation_yearly"]) == 9 * 3 * 2
    tests = tables["paired"].set_index(["code", "period"])
    assert len(tests) == 4 * 74
    candidate = tests.loc["R45_HF_W05", "stage1"]
    assert candidate.reset_wins == 8 and candidate.dsr_trials == 73
    assert candidate.dsr_trials_padded == 302
    assert candidate.dsr >= candidate.dsr_padded
    assert candidate.delta_sharpe_low > 0
    assert tests.loc[("RESID_LINEAR_N01", "stage1"), "reset_ties"] == 8
    assert tests.loc[("RESID_LINEAR_N01", "stage2"), "p_sharpe_holm"] == 1.
    holdout = tests.loc["R7_REF", "holdout"]
    before = base["stage1"][:16 * 6].copy()
    before[0] = 0.
    assert holdout.start_nav == pytest.approx(s.prior.INITIAL * np.prod(1 + before))
    assert holdout.net_return == pytest.approx(np.prod(1 + base["stage1"][16 * 6:]) - 1)
    assert np.isnan(holdout.p_holm)
    perm = tables["permutation"].set_index(["code", "period", "risk"])
    assert len(perm) == 4 * 3 * 2
    assert perm.loc[("RESID_LINEAR", "stage2", "native"), "p_perm"] == 1 / 51
    assert perm.loc[("R45_HF_W10", "stage2", "native"), "p_perm"] == 1 / 11
    assert perm.loc[("R45_HF_W05", "stage1", "fixed"), "rank"] == 11
    assert perm.loc[("RESID_LINEAR", "stage1", "fixed"), "p_perm"] == 1.
    paths = tables["counterfactual"]
    assert len(paths) == 73 * 13
    np.testing.assert_allclose(paths.fixed_minus_ref + paths.native_minus_fixed,
                               paths.native_minus_ref, atol=1.e-14)
    assert set(paths.loc[paths.code == "R45_HF_W05", "period"]) == {
        *s.PERIODS, *(str(y) for y in range(2018, 2027))
    }
    with pytest.raises(ValueError, match="Incomplete"):
        s._controls(tables["metrics"].iloc[1:], "period")
