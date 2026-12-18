"""Small, entirely synthetic tests for the account and data contracts."""

import json

import numpy as np
import pandas as pd
import pytest

from core.research_integrity_v2.tests_failure_cases import run_unit_tests

from .accounts import scenarios, top_keys
from .common import HEADS, KEY, SIG, fingerprint
from .controls import scramble_base
from .data import height
from .features import RACE, build_features
from .models import asymmetric, decision, merge_heads, query_decay
from .screen import catalog, composite, inspect_one, read_series


def test_legacy_integrity_checks(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    import core

    source = Path(
        os.environ.get("HISTORICAL_RESEARCH_ROOT", Path(__file__).resolve().parents[4])
    )
    monkeypatch.setattr(core, "__path__", [*core.__path__, str(source / "core")])
    result = run_unit_tests(tmp_path)
    assert result["failed"] == 0 and result["total"] > 0
    # Historical parity checks read frozen evidence, never replace old outputs.
    from core.round22_3 import tests as legacy

    monkeypatch.setattr(legacy, "ROUND22_3_ROOT", source / "result/round22_3")
    monkeypatch.setattr(
        legacy,
        "dump_json",
        lambda _, result: (tmp_path / "evidence.json").write_text(json.dumps(result)),
    )
    evidence = legacy.run_tests()
    assert evidence["n_failed"] == 0 and evidence["n"] > 0


def test_lagged_market_and_matured_cohorts():
    dates = pd.bdate_range("2021-05-03", periods=26, name="trade_date")
    idx = pd.MultiIndex.from_product([dates, list("ABC")], names=KEY)
    day = idx.get_level_values(0)
    p = pd.DataFrame(index=idx)
    for col in [*RACE, "g0_turnover", "ind_seal_rate_excess"]:
        p[col] = np.tile([0.01, 0.03, 0.02], 26)
    p["label_e2_net"] = np.where(day == dates[7], -0.08, 0.035)
    p["next2_date"] = day + pd.offsets.BDay(2)
    events = pd.DataFrame(
        {"tradable": True, "close_limit": day == dates[7], "entry": day + pd.offsets.BDay()},
        index=idx,
    )
    h = pd.DataFrame({"height": np.arange(26)}, index=dates)
    x = build_features(p, events, h)
    assert x.loc[(dates[10], "A"), "regime_height"] == 9
    assert x.loc[(dates[8], "A"), "regime_conversions"] == 0
    assert x.loc[(dates[9], "A"), "regime_conversions"] == 1
    assert x.loc[(dates[9], "A"), "regime_crash"] == 0
    assert x.loc[(dates[10], "A"), "regime_crash"] == 1
    assert x.loc[(dates[0], "B"), "race_margin_d1_open_gap"] == pytest.approx(0.01)
    assert x.loc[(dates[0], "A"), "race_rank_d1_open_gap"] == pytest.approx(1 / 3)
    assert x.loc[(dates[0], "C"), "race_margin_d1_open_gap"] == 0
    assert pd.isna(x.loc[(dates[19], "C"), "regime_crowding"])
    assert np.isfinite(x.loc[(dates[20], "C"), "regime_crowding"])


def test_streak_follows_market_sessions():
    dates = pd.DatetimeIndex(
        ["2020-02-06", "2020-02-07", "2020-02-10", "2020-02-11", "2020-02-12"]
    )
    events = pd.DataFrame({"trade_date": dates[[0, 1, 2, 4]], "instrument_id": "A"})
    assert height(events, dates).tolist() == [1, 2, 3, 0, 1]


def test_fusion_uses_eligibility_before_percentiles():
    idx = pd.MultiIndex.from_product([[pd.Timestamp("2020-02-01")], list("abc")], names=KEY)
    a = pd.DataFrame({"r": [1.0, 2.0, 3.0], "crash": [0.2, 0.1, 0.3]}, index=idx)
    b = pd.DataFrame({"r": [3.0, 2.0, 1.0]}, index=idx)
    z = pd.DataFrame({"d1_open_gap": [-0.02, -0.01, 0.08]}, index=idx)
    out = merge_heads([a, b], z)
    assert list(out.index.get_level_values(1)) == ["b", "c"]
    assert out.r.tolist() == pytest.approx([0.95, 0.55])


def test_decay_and_target():
    now = pd.Timestamp("2023-01-01")
    weights = query_decay([now - pd.Timedelta(days=548), now], now)
    assert weights[0] == pytest.approx(0.5, abs=0.001) and weights[1] == 1
    np.testing.assert_allclose(asymmetric(np.array([-0.08, 0, 0.02])), [-0.12, 0, 0.02])


def test_decision_excludes_late_label():
    d = pd.to_datetime(["2021-07-13", "2021-10-01"])
    idx = pd.MultiIndex.from_product([d, list("ABC")], names=KEY)
    signals = pd.DataFrame(
        {
            "base": [1.0, 0.9, 0.8] * 2,
            "M1": [1.0, 0.9, 0.8] * 2,
            "M2": [1.0, 0.9, 0.8] * 2,
            "crash": [0.8, 0.1, 0.3] * 2,
        },
        index=idx,
    )
    labels = pd.DataFrame(
        {
            "actual_exit_date": pd.to_datetime(["2021-07-15"] * 3 + ["2022-01-05"] * 3),
            "tradable": True,
            "label_exit_rule_net": [-0.2, 0.03, 0.02, 1.0, 0.0, -0.3],
        },
        index=idx,
    )
    pick = decision(signals, labels, 2022)
    labels.iloc[3:, 2] = -9.0
    assert decision(signals, labels, 2022) == pick
    assert pick["penalty"] in (0.5, 1.0) and pick["chosen"] == "M3"


def test_scenario_contract_and_no_promotion():
    f = pd.DataFrame(
        {
            "signal_date": pd.Timestamp("2020-01-03"),
            "instrument_id": list("ABCD"),
            "score": [0.9, 0.8, 0.7, 0.6],
            "allocation_multiplier": 1.0,
        }
    )
    e = f[SIG].assign(open_limit_up=[True, False, False, False], gap=[0.10, 0.07, 0.04, 0.05])
    s = scenarios(f, e)
    assert (
        s["S1"][1] == {"buy_extra_slippage_bps": 10}
        and s["S2"][1]["buy_extra_slippage_bps"] == 20
    )
    assert s["S3"][0].instrument_id.tolist() == ["B"]
    assert s["S4"][0].allocation_multiplier.tolist() == [0.5, 0.5]
    assert s["S5"][0].instrument_id.tolist() == ["B"]
    assert s["S3R"][0].instrument_id.tolist() == ["B", "C"]
    assert top_keys(f.sample(frac=1, random_state=1)).instrument_id.tolist() == ["A", "B"]


def test_external_read_only_integrity_and_cut(tmp_path):
    for g in ("structure", "risk"):
        (tmp_path / g).mkdir()
    key = "a" * 64
    p = tmp_path / "structure" / (key + ".parquet")
    pd.DataFrame(
        {
            "date": pd.to_datetime(["2021-05-06", "2021-05-06", "2025-01-03"]),
            "instrument_id": ["AA", "BB", "AA"],
            "value": [5.0, 1.0, 18.0],
        }
    ).to_parquet(p, index=False)
    manifest = tmp_path / "structure/manifest.json"
    manifest.write_text(json.dumps([{"factor_id": key, "sha256": fingerprint(p)}]))
    manifest.chmod(0o400)
    empty = tmp_path / "risk/manifest.json"
    empty.write_text("[]")
    empty.chmod(0o400)
    with pytest.raises(ValueError):
        catalog(tmp_path)
    p.chmod(0o400)
    files = catalog(tmp_path)
    s = read_series(files["structure"][key], development=True)
    assert len(s) == 2 and s.index.get_level_values(0).max().year == 2021
    c = composite(files, {"structure": [key], "risk": []}, s.index)
    assert c.external_structure.tolist() == [1.0, 0.5]
    p.chmod(0o600)
    p.write_bytes(b"changed")
    p.chmod(0o400)
    with pytest.raises(ValueError):
        catalog(tmp_path)


def test_no_silent_external_field_or_link(tmp_path):
    (tmp_path / "structure").mkdir()
    file = tmp_path / "structure/manifest.json"
    file.write_text('[{"factor_id":"x","sha256":"y","source":"no"}]')
    file.chmod(0o400)
    with pytest.raises(ValueError):
        catalog(tmp_path)
    file.unlink()
    file.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError):
        catalog(tmp_path)


def test_no_unearned_orthogonality():
    dates = pd.to_datetime([f"{y}-06-01" for y in range(2018, 2024)])
    idx = pd.MultiIndex.from_product([dates, list("ABC")], names=KEY)
    v = np.tile([0.1, 0.2, 0.3], 6)
    d = pd.DataFrame({c: v for c in HEADS[0].features}, index=idx)
    d = d.assign(label_exit_rule_net=v, score=-v, residual=v, calibrated=v)
    receipt = inspect_one("structure", "fixture", d, d.d1_open_gap)
    assert receipt["max_abs_spearman"] == pytest.approx(1.0)
    assert receipt["status"] == "FAIL" and receipt["failures"] == "correlation"
    assert receipt["positive_year_share"] == 1.0


def test_permutation_keeps_missingness_and_dates():
    idx = pd.MultiIndex.from_product(
        [pd.date_range("2020-01-01", periods=3), list("ABCDE")], names=KEY
    )
    f = pd.DataFrame(
        {"x": np.arange(15, dtype=float), "y": np.tile([1.0, 2.0, np.nan, 3.0, 4.0], 3)},
        index=idx,
    )
    shuffled = scramble_base(f, ["x", "y"])
    pd.testing.assert_frame_equal(f.isna(), shuffled.isna())
    pd.testing.assert_frame_equal(f.groupby(level=0).sum(), shuffled.groupby(level=0).sum())


def test_no_matching_keys_fail_all_external_gates():
    dates = pd.to_datetime(["2018-11-01", "2019-12-03"])
    idx = pd.MultiIndex.from_product([dates, list("ABC")], names=KEY)
    d = pd.DataFrame({c: 1.0 for c in HEADS[0].features}, index=idx)
    d = d.assign(label_exit_rule_net=0.01, score=0.3, residual=-0.29, calibrated=0.03)
    receipt = inspect_one("risk", "fixture", d, pd.Series(index=idx, dtype=float))
    assert receipt["failures"] == "correlation|residual|stability|top2"
    assert receipt["matched"] == 0 and receipt["status"] == "FAIL"


def test_frozen_screen_handles_empty_delivery_and_detects_tampering(monkeypatch, tmp_path):
    import shutil

    from . import common, screen

    out = tmp_path / "out"
    monkeypatch.setattr(screen, "ROOT", out)
    out.mkdir()
    for name in ("frozen_manifest.json", "multiple_testing_registry.csv"):
        shutil.copy(common.OUT / name, out / name)
    monkeypatch.setattr(common, "OUT", out)
    monkeypatch.setattr(screen, "OUT", out)
    monkeypatch.setattr(screen, "inputs", list)
    for group in ("risk", "structure"):
        dest = tmp_path / group
        dest.mkdir()
        p = dest / "manifest.json"
        p.write_text("[]")
        p.chmod(0o400)
    monkeypatch.setattr(
        "sys.argv",
        [
            "screen",
            "--external-factor-dir",
            str(tmp_path),
            "--structure-attempts",
            "2",
            "--risk-attempts",
            "0",
        ],
    )
    screen.main()
    assert common.validate_screen()["passed"] == {"structure": [], "risk": []}
    with pytest.raises(RuntimeError):
        common.check_composite()
    (out / "external_gate.csv").write_text("ignored")
    with pytest.raises(ValueError):
        common.validate_screen()


def test_admitted_single_group_is_frozen_before_full_composite(monkeypatch, tmp_path):
    import shutil

    from . import common, screen

    out = tmp_path / "out"
    monkeypatch.setattr(screen, "ROOT", out)
    out.mkdir()
    for name in ("frozen_manifest.json", "multiple_testing_registry.csv"):
        shutil.copy(common.OUT / name, out / name)
    for module in (common, screen):
        monkeypatch.setattr(module, "OUT", out)
        monkeypatch.setattr(module, "PRIV", tmp_path)
    monkeypatch.setattr(screen, "DATA", tmp_path)
    dates = pd.to_datetime([f"{y}-06-03" for y in range(2018, 2025)])
    idx = pd.MultiIndex.from_product([dates, list("ABCD")], names=KEY)
    all_rows = idx.to_frame(index=False)
    all_rows.to_parquet(tmp_path / "five_candidate.parquet", index=False)
    v = np.tile([0.01, 0.02, 0.03, 0.04], 7)
    z = np.tile([2.0, 4.0, 1.0, 3.0], 7)
    dev = pd.DataFrame({c: z for c in HEADS[0].features}, index=idx)
    dev = dev.assign(label_exit_rule_net=v, score=-v, residual=2 * v, calibrated=v).loc[:"2023"]
    monkeypatch.setattr(screen, "inputs", lambda: dev)
    key = "0" * 63 + "1"
    for group in ("risk", "structure"):
        dest = tmp_path / group
        dest.mkdir()
        p = dest / "manifest.json"
        files = []
        if group == "structure":
            q = dest / (key + ".parquet")
            all_rows.rename(columns={"trade_date": "date"}).assign(value=v).to_parquet(
                q, index=False
            )
            q.chmod(0o400)
            files = [{"factor_id": key, "sha256": fingerprint(q)}]
        p.write_text(json.dumps(files))
        p.chmod(0o400)
    args = [
        "screen",
        "--external-factor-dir",
        str(tmp_path),
        "--structure-attempts",
        "2",
        "--risk-attempts",
        "1",
    ]
    monkeypatch.setattr("sys.argv", args)
    screen.main()
    receipt = common.validate_screen()
    assert receipt["passed"] == {"structure": [key], "risk": []}
    assert receipt["eligible"] == 24
    common.check_composite()
    signal = pd.read_parquet(tmp_path / "composite.parquet")
    assert len(signal) == 28 and list(signal) == ["external_structure"]
    assert signal.iloc[-1, 0] == 1.0
    screen.main()
    args[-1] = "2"
    with pytest.raises(RuntimeError):
        screen.main()
    (tmp_path / "composite.parquet").write_bytes(b"bad")
    with pytest.raises(ValueError):
        common.check_composite()
