"""Synthetic accounts exercise the locked decision pipeline without reading any actual NAV."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from . import stats as st


def test_holdout_keeps_boundary_move_and_capital():
    dates = pd.to_datetime(
        ["2023-12-28", "2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04"]
    )
    levels = pd.Series([300000, 500000, 400000, 440000, 484000], index=dates)
    obs, daily = st.window(levels, "2024-01-01", "2024-12-31")
    assert obs["nav_start"] == 500000
    assert obs["n_obs"] == 3
    assert obs["total_return"] == pytest.approx(-0.032)
    assert obs["max_drawdown"] == pytest.approx(-0.20)
    np.testing.assert_allclose(daily.to_numpy(), [-0.2, 0.1, 0.1])


def test_invalid_dates_values_or_pair_alignment_fail_closed():
    dates = pd.date_range("2019-01-01", periods=65)
    nav = pd.DataFrame({"trade_date": dates, "total_asset": np.arange(1, 66)})
    with pytest.raises(ValueError):
        st.nav_series(nav.iloc[::-1])
    with pytest.raises(ValueError):
        st.nav_series(nav.assign(total_asset=np.nan))
    with pytest.raises(ValueError):
        st.nav_series(pd.concat([nav, nav.iloc[[-1]]]))
    series = st.nav_series(nav)
    with pytest.raises(ValueError):
        st.paired(series, series.shift(1, freq="D"), block=20, draws=50, seed=4)


def test_dsr_floor_nonnormality_and_trials():
    daily = np.tile(np.array([0.01, 0.005, -0.012]), 100)
    result = st.dsr(daily, 25, 0)
    assert result["deflation_std"] == pytest.approx(1 / math.sqrt(299))
    sr = result["daily_sr"]
    skew = result["skew"]
    pearson = result["pearson_kurtosis"]
    expected = norm.cdf(
        (sr - result["benchmark_daily_sr"])
        * math.sqrt(299)
        / math.sqrt(1 - skew * sr + (pearson - 1) * sr**2 / 4)
    )
    assert result["dsr"] == pytest.approx(expected)
    assert st.dsr(daily, 26, 0)["dsr"] < expected
    assert st.dsr(daily, 25, 0.12)["dsr"] < expected
    assert st.dsr(np.zeros(128), 25, 0)["dsr"] is None


def test_paired_bootstrap_reproducible_common_indices():
    left = pd.Series(np.random.default_rng(4).normal(0, 0.01, 257))
    args = {"block": 20, "draws": 301, "seed": 7}
    zero = st.paired(left, left, **args)
    assert zero["sharpe_delta_low"] == zero["sharpe_delta_high"] == 0
    result = st.paired(left + 0.001, left, **args)
    assert result == st.paired(left + 0.001, left, **args)
    assert result["annualized_mean_delta_low"] == pytest.approx(0.252)
    assert result["annualized_mean_delta_high"] == pytest.approx(0.252)
    assert result["sharpe_delta_low"] > 0


def registry():
    rows = [{"attempt": k, "trials": int(k != "V5")} for k in st.MAN["hypotheses"]]
    rows += [
        {"attempt": f"{k}_lambda_{v}", "trials": 1}
        for k in ["M3", "C_FULL"]
        for v in st.MAN["lambda_grid"]
    ]
    rows += [{"attempt": k, "trials": None} for k in ["structure", "risk"]]
    return pd.DataFrame(rows).assign(status="PENDING")


SCREEN = {"counts": {"structure": 21, "risk": 12}, "passed": {"structure": [], "risk": []}}


def test_registry_counts_blocked_and_failed_attempts():
    table, count = st.load_registry(registry(), SCREEN)
    assert count == 13 + 8 + 21 + 12
    assert table.at["risk", "status"] == "FAIL"
    with pytest.raises(ValueError):
        st.load_registry(registry().iloc[1:], SCREEN)
    with pytest.raises(ValueError):
        st.load_registry(registry(), SCREEN | {"counts": {"structure": 0, "risk": -1}})


def gate(full, **checks):
    return {
        "gate_id": st.STAT["gate"],
        "flags": checks,
        "economically_material": all(checks.values()),
    }


def test_joint_gates_require_every_stress_except_replacement():
    metrics = {}
    for code, score in [("V5", 1.0), ("M1", 2.0)]:
        for period in ["outer", st.HOLD]:
            for scenario in st.MAN["scenarios"]:
                metrics[code, scenario, period] = {
                    "sharpe": score,
                    "cagr": 0.1 * score,
                    "max_drawdown": -0.2,
                    "outside_gain": score,
                }
    hashes = {"V5": "a", "M1": "b"}

    def decision(prob=0.95, valid=True):
        return st.verdicts("M1", metrics, hashes, prob, valid, gate)[0]

    metrics["M1", "S3R", "outer"]["sharpe"] = -4
    assert decision()["status"] == "PASS"
    assert decision(0.949)["failed"] == ["dsr"]
    assert decision(valid=False)["failed"] == ["integrity"]
    metrics["M1", "S5", "outer"]["max_drawdown"] = -0.221
    assert decision()["failed_stress"] == ["S5"]
    metrics["M1", "S0", st.HOLD]["cagr"] = 0.1
    assert decision()["failed"] == ["holdout", "stress"]
    hashes["V5"] = "b"
    assert "economic" in decision()["failed"]


def test_full_reporting_with_no_admitted_external_signals(monkeypatch):
    codes = [k for k in st.MAN["hypotheses"] if k not in st.EXTERNAL]
    dates = pd.bdate_range("2018-01-01", "2026-07-24")
    rng = np.random.default_rng(4)
    returns = rng.normal(0.0004, 0.01, len(dates))
    data = {}
    rows = []
    for i, code in enumerate(codes):
        for s in st.MAN["scenarios"]:
            levels = np.cumprod(1 + returns - i * 1e-5)
            data[code, s] = pd.Series(levels / levels[0] * 300000, index=dates)
            rows.append(
                {"code": code, "scenario": s, "completed_trades": 5, "sha256_top2": str(i)}
            )
    monkeypatch.setattr(st, "check_anchor", lambda *args: None)
    monkeypatch.setitem(st.STAT, "paired_bootstrap", {"block": 20, "draws": 10, "seed": 17})
    reg, count = st.load_registry(registry(), SCREEN)
    tables, results = st.calculate(codes, data, pd.DataFrame(rows), count, True, gate)
    decision = st.decision_record(results, count, True)
    assert decision["decision"] == st.KEEP and not decision["AUTO_PROMOTE"]
    assert len(tables["execution_stress"]) == len(codes) * 3 * 7
    assert len(tables["paired_bootstrap"]) == (len(codes) - 1) * 2
    final = st.update_registry(reg, results)
    assert not final.status.eq("PENDING").any()
    assert final.loc[final.attempt.eq("C_FULL"), "status"].item() == "BLOCKED"
    _repeated, again = st.load_registry(final, SCREEN)
    assert again == count
    report, brief = st.markdown(tables, decision, SCREEN)
    assert "C_EXT_ONLY" in report and "BLOCKED" in report
    assert st.KEEP in brief


def test_stress_evidence_cannot_swap_scenario_or_nav():
    receipt = {
        "code": "V5",
        "scenario": "S1",
        "nav_sha256": "a" * 64,
        "validation_hooks": {"buy_extra_slippage_bps": 10},
        "fee_schedule": st.FEE,
        "binding": {"source": "test"},
        "sha256_top2": "b" * 64,
    }
    expected = receipt["binding"]
    st.validate_receipt(receipt, "V5", "S1", "a" * 64, expected)
    with pytest.raises(ValueError):
        st.validate_receipt(receipt, "V5", "S1", "a" * 64, {"source": "stale"})
    with pytest.raises(ValueError):
        st.validate_receipt(receipt, "V5", "S1", "b" * 64, expected)
    with pytest.raises(ValueError):
        st.validate_receipt(receipt | {"scenario": "S2"}, "V5", "S2", "a" * 64, expected)
    with pytest.raises(ValueError):
        st.validate_receipt(receipt | {"sha256_top2": "na"}, "V5", "S1", "a" * 64, expected)


def test_reference_guard_checks_account_counts_and_final_nav():
    control = st.MAN["baseline"] | {"n_obs": 2075}
    receipt = {"completed_trades": 1107}
    st.check_anchor(control, receipt)
    with pytest.raises(ValueError):
        st.check_anchor(control | {"nav_end": control["nav_end"] + 0.1}, receipt)
    with pytest.raises(ValueError):
        st.check_anchor(control, {"completed_trades": 1106})


def test_real_economic_gate_thresholds_and_numeric_drift(monkeypatch):
    from core.round22_3 import contract

    st.check_gate_config(contract.ECONOMIC_MATERIALITY)
    with pytest.raises(ValueError):
        st.check_gate_config(contract.ECONOMIC_MATERIALITY | {"delta_cagr_min_abs": 0.0})
    obs = st.MAN["baseline"] | {"cagr": 0.57, "sharpe": 2.0, "nav_end": 14000000.0}
    kwargs = {"top_changed": True, "fee_same_direction": True, "not_only_year": True}
    result = st.economic_gate(obs, **kwargs)
    assert result["economically_material"]
    assert not st.economic_gate(obs | {"max_drawdown": -0.27}, **kwargs)[
        "economically_material"
    ]
    monkeypatch.setattr(
        contract, "material_vs_v5", lambda *a, **k: result | {"delta_cagr": 0.0}
    )
    with pytest.raises(ValueError):
        st.economic_gate(obs, **kwargs)
