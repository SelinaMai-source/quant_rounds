"""Only fabricated cash paths are used for these attribution tests."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from core.round45 import attribution as a


def daily(dates, returns):
    asset = a.prior.INITIAL * np.cumprod(1.0 + np.asarray(returns))
    actual = asset / np.r_[a.prior.INITIAL, asset[:-1]] - 1.0
    return pd.DataFrame(
        {
            "trade_date": pd.to_datetime(dates),
            "total_asset": asset,
            "daily_return": actual,
            "trades": 0,
            "wins": 0,
        }
    )


def test_carry_uses_previous_close_and_preserves_first_daily_change():
    x = daily(["2024-12-30", "2024-12-31", "2025-01-02", "2025-12-31"], [0, 0.3, -0.2, 0.5])
    assert a._return(x, carry=True) == pytest.approx(0.2)
    assert a._return(x) == pytest.approx(0.56)
    with pytest.raises(ValueError, match="prior close"):
        a._return(x.iloc[2:], carry=True)
    x.loc[2, "daily_return"] = 0.0
    with pytest.raises(AssertionError):
        a._return(x, carry=True)


def test_alternate_fused_ties_not_counted_twice():
    x = a._decompose("a", "stage1", 0.1, 0.05, 0.45, 0.22, 0.14)
    assert x["ties"] == pytest.approx(-0.05)
    assert x["selection"] == pytest.approx(0.17)
    assert x["risk"] == pytest.approx(-0.08)
    assert x["fused_only"] == pytest.approx(0.35)
    assert x["total"] == pytest.approx(x["ties"] + x["selection"] + x["risk"])


def fabricated(stage, code):
    dates = {
        "stage1": [f"{y}-12-29" for y in range(2018, 2025)] + ["2025-01-02", "2025-12-31"],
        "stage2": ["2026-01-05", "2026-07-24"],
        "reset_2025": ["2025-01-02", "2025-12-31"],
    }[stage]
    if code in (a.REF, a.ORDINAL):
        value = 0.0
    else:
        suffix = next((s for s in ("_TIE", "_FIX", "_FUSED") if code.endswith(s)), "")
        value = {"_TIE": 0.02, "_FIX": 0.04, "_FUSED": 0.07, "": 0.08}[suffix]
        if "_N" in code:
            value *= int(code.split("_N")[1][:2]) / 50
    r = [0.0] * len(dates)
    if stage == "stage1":
        r[-2] = 0.1
    r[-1] = value
    return daily(dates, r)


def register(directory):
    rows = [(a.REF, "baseline", "", ""), (a.ORDINAL, "order_identity", "", "")]
    for i, code in enumerate(a.CODES):
        for suffix, role in (
            ("", "replication" if i == 0 else "permutation"),
            ("_TIE", "within_head_ties"),
            ("_FIX", "fixed"),
            ("_FUSED", "fused_ties"),
        ):
            rows.append((code + suffix, role, a.REAL, i or ""))
    registry = directory / "multiple_testing_registry.csv"
    pd.DataFrame(rows, columns=["code", "role", "base", "seed"]).to_csv(registry, index=False)
    design = {
        "residual": {"column": "fb_open_count", "seeds": list(range(1, 51))},
        "registry_sha256": hashlib.sha256(registry.read_bytes()).hexdigest(),
        "stages": {"stage2": ["2026-01-01", "2026-07-24"]},
        "attribution": {"order": "test"},
    }
    (directory / "frozen_manifest.json").write_text(json.dumps(design))


def test_full_synthetic_attribution_and_null_completeness(tmp_path, monkeypatch):
    register(tmp_path)
    monkeypatch.setattr(a, "OUT", tmp_path)
    monkeypatch.setattr(a, "_read", fabricated)
    details, summaries = a.run()
    assert len(details) == 204 and len(summaries) == 20
    obs = details.loc[details.code == a.REAL].set_index("period")
    assert obs.at["2025", "total"] == pytest.approx(0.088)
    assert obs.at["reset_2025", "total"] == pytest.approx(0.08)
    assert obs.at["stage2", "risk"] == pytest.approx(0.04)
    null = summaries.set_index(["period", "component"])
    assert null.at[("stage2", "total"), "percentile"] == pytest.approx(98)
    assert null.at[("stage2", "total"), "median"] == pytest.approx(0.0408)
    assert (tmp_path / "attribution_null.csv").exists()
    with pytest.raises(ValueError, match="all 50"):
        a._summary(details.iloc[:-1])
    (tmp_path / "multiple_testing_registry.csv").write_text("changed")
    with pytest.raises(ValueError, match="register"):
        a._check_design()


def test_ordinal_identity_checks_entire_path(monkeypatch):
    def changed(stage, code):
        x = fabricated(stage, code)
        if stage == "stage1" and code == a.ORDINAL:
            x.at[2, "trades"] = 1
        return x

    monkeypatch.setattr(a, "_read", changed)
    with pytest.raises(AssertionError):
        a._calendars()
