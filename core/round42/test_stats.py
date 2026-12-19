"""Synthetic account tests. No live ledgers are used."""

import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kurtosis, norm, skew

from core.round42 import stats as s


def test_reset_uses_previous_close_and_single_net_transfer():
    index = pd.to_datetime(
        ["2019-01-02", "2019-01-03", "2019-01-31", "2019-02-01", "2019-02-04"]
    )
    a = pd.Series([300_000, 330_000, 360_000, 324_000, 360_000], index=index)
    b = pd.Series([300_000, 270_000, 300_000, 360_000, 300_000], index=index)
    nav, log = s.capital_mix(a, b, 0.8)
    # Before reset the first sleeve holds 288000, target is 278400.
    after = 348_000 - 9600 * 0.001
    np.testing.assert_allclose(nav, [300_000, 318_000, 348_000, after * 0.96, after])
    assert len(log) == 2 and log[0]["fee"] == 0
    assert log[1]["transfer"] == pytest.approx(9600)
    assert log[1]["fee"] == pytest.approx(9.6)
    same, log = s.capital_mix(a, a, 0.7)
    pd.testing.assert_series_equal(a, same, check_dtype=False)
    assert sum(row["fee"] for row in log) == 0
    with pytest.raises(ValueError):
        s.capital_mix(a, b.iloc[:-1], 0.7)


@pytest.mark.parametrize("sigma", [0.0, 0.2])
def test_dsr_units_floor_and_trials(sigma):
    x = np.random.default_rng(42).normal(0.001, 0.01, 800)
    row = s.dsr(x, sigma)
    sr = x.mean() / x.std(ddof=1)
    se = math.sqrt(
        (
            1
            - skew(x, bias=False) * sr
            + (kurtosis(x, fisher=False, bias=False) - 1) * sr * sr / 4
        )
        / 799
    )
    effective = max(sigma, 1 / math.sqrt(799))
    threshold = effective * (
        (1 - np.euler_gamma) * norm.ppf(1 - 1 / 246)
        + np.euler_gamma * norm.ppf(1 - 1 / (246 * math.e))
    )
    assert row["deflation_std_246"] == pytest.approx(effective)
    assert row["daily_sr"] == pytest.approx(sr)
    assert row["sr_standard_error"] == pytest.approx(se)
    assert row["dsr_246"] == pytest.approx(norm.cdf((sr - threshold) / se))


def test_gates_reject_nonpositive_holdout_stress_and_outside():
    rows = {
        (s.A, scenario, p): {
            "delta_sharpe": 0.05,
            "delta_cagr": 0.01,
            "delta_max_drawdown": -0.02,
            "nav_relative_gain": 0.01,
            "delta_outside_gain": 0.001,
            "dsr_246": 0.95,
        }
        for scenario in s.SCENARIOS
        for p in s.PERIODS
    }
    assert s.verdict(s.A, rows)["status"] == "PASS"
    rows[s.A, "S0", "holdout"]["delta_cagr"] = 0
    rows[s.A, "S0", "full"].update(delta_outside_gain=0, dsr_246=0.9499)
    rows[s.A, "S3", "full"]["delta_sharpe"] = 0
    rows[s.A, "S5", "full"]["delta_max_drawdown"] = -0.020001
    result = s.verdict(s.A, rows)
    assert result["failed"] == ["economic", "holdout", "stress", "dsr"]
    assert result["failed_stress"] == ["S3", "S5"]
    assert result["failed_economic"] == ["outside"]


def _dates():
    def section(lo, hi, n):
        index = pd.bdate_range(lo, hi)
        return index[np.linspace(0, len(index) - 1, n, dtype=int)]

    return section("2018-01-02", "2023-12-29", 1457).append(
        section("2024-01-02", "2026-07-24", 619)
    )


def _fixture(root):
    dates = _dates()
    rng = np.random.default_rng(871)
    ref = rng.normal(0.0012, 0.01, len(dates) - 1)
    sleeve = rng.normal(0.0012, 0.012, len(dates) - 1)
    shuffled = rng.normal(0.0, 0.012, len(dates) - 1)
    trades = pd.DataFrame({"actual_exit_date": dates[1::3], "ret": ref[::3]})
    for code in (*s.REFERENCES, s.A, s.SLEEVE):
        for scenario in s.SCENARIOS if code in s.REFERENCES else (*s.SCENARIOS, *s.CONTROLS):
            folder = root / code / scenario
            folder.mkdir(parents=True)
            raw = sleeve if code == s.SLEEVE else ref
            costs = int(scenario[-1]) * 0.00001 if scenario in s.SCENARIOS else 0.0
            x = raw - costs + (0.001 if code == s.A else 0.0)
            exits = trades
            if scenario == "ALLNAN":
                x = ref
                if code == s.SLEEVE:
                    x, exits = np.zeros_like(ref), pd.DataFrame()
            if scenario == "SHUFFLE":
                x = shuffled
            nav = pd.DataFrame(
                {"trade_date": dates, "total_asset": s.INITIAL * np.r_[1.0, (1 + x).cumprod()]}
            )
            nav.to_parquet(folder / "nav.parquet", index=False)
            exits.to_parquet(folder / "trades.parquet", index=False)
    return ref, sleeve


def test_end_to_end_blocked_controls_and_alignment(tmp_path):
    root = tmp_path / "private" / "accounts"
    ref, sleeve = _fixture(root)
    report = s.run(tmp_path)
    json.dumps(report, allow_nan=False)
    assert report["blocked"] == [s.B]
    assert report["designs"][s.B]["status"] == "BLOCKED"
    assert report["trials"] == 246 and len(report["dispersion_codes"]) == 7
    assert report["ready_for_review"] == [s.A, *s.MIXES]
    assert report["decision"] == "V1_CANDIDATE_READY_FOR_REVIEW"
    assert report["AUTO_PROMOTE"] is report["PRODUCTION_CONFIG_CHANGED"] is False
    design = report["designs"][s.A]
    assert design["dev_year_wins"] == 6
    assert design["controls"]["ALLNAN"]["delta_sharpe"] == pytest.approx(0)
    assert design["paired"]["full"]["sharpe_delta_low"] > 0
    assert design["paired"]["holdout"]["n"] == 619
    ledger = report["designs"][s.REF]
    assert ledger["dev"]["nav_end"] == ledger["holdout"]["nav_start"]
    assert ledger["holdout"]["total_return"] == pytest.approx(np.prod(1 + ref[1456:]) - 1)
    control = report["designs"][s.SLEEVE]["controls"]["ALLNAN"]
    assert control["completed_trades"] == control["total_return"] == 0
    assert control["trade_win_rate"] is control["sharpe"] is None
    for code in s.MIXES:
        blend = report["designs"][code]
        cash_mix = blend["controls"]["ALLNAN"]
        assert blend["rebalance_fee"] == pytest.approx(0.001 * blend["transfer"])
        assert blend["rebalance_count"] == 102
        assert blend["full"]["completed_trades"] == 2 * ledger["full"]["completed_trades"]
        assert cash_mix["completed_trades"] == ledger["full"]["completed_trades"]
        assert cash_mix["total_return"] != ledger["full"]["total_return"]
    metrics = pd.read_csv(tmp_path / "metrics.csv")
    dev = metrics[(metrics.scenario == "S0") & (metrics.period == "dev")]
    assert report["development_daily_sr_std"] == pytest.approx(dev.daily_sr.std(ddof=1))
    assert len(metrics) == 7 * 6 * 3
    assert len(pd.read_csv(tmp_path / "controls.csv")) == 4 * 2 * 3
    assert len(pd.read_csv(tmp_path / "stress.csv")) == 7 * 5
    intervals = pd.read_csv(tmp_path / "paired.csv")
    assert (intervals.sharpe_delta_valid == 5000).all() and (intervals.block == 20).all()
    corr = pd.read_csv(tmp_path / "correlations.csv").set_index(["code_a", "code_b", "period"])
    assert corr.loc[(s.REF, s.SLEEVE, "full"), "pearson"] == pytest.approx(
        np.corrcoef(ref, sleeve)[0, 1]
    )
    assert len(corr) == 3 * 21

    bad = root / s.SLEEVE / "ALLNAN" / "trades.parquet"
    bad.write_bytes((root / s.SLEEVE / "S0" / "trades.parquet").read_bytes())
    with pytest.raises(ValueError, match="Cash control"):
        s.run(tmp_path)


def test_missing_scenario_not_silently_blocked(tmp_path):
    root = tmp_path / "private" / "accounts"
    _fixture(root)
    (root / s.A / "S2" / "nav.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        s.run(tmp_path)
