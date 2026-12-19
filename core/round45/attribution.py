"""Conditional arithmetic return decomposition of the residual replay.

The head-tie intervention precedes the remaining order changes, then sizing.
Each step includes its subsequent cash and compounding effects. The fused-tie
replay is a separate diagnostic and never a fourth additive contribution.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.round27.io import write_text
from core.round44 import stats as prior

OUT = Path(__file__).resolve().parents[2] / "result/round45"
REF = prior.REF
ORDINAL = "ORDINAL_REF"
REAL = "RESID_LINEAR"
CODES = (REAL, *(f"{REAL}_N{i:02d}" for i in range(1, 51)))
PERIODS = ("stage1", "2025", "reset_2025", "stage2")
FIELDS = ["trade_date", "total_asset", "daily_return", "trades", "wins"]
COMPONENTS = ("ties", "selection", "risk", "total", "fused_only")


def _check_design():
    design = json.loads((OUT / "frozen_manifest.json").read_bytes())
    registry = OUT / "multiple_testing_registry.csv"
    with registry.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    seeds = design["residual"]["seeds"]
    if (actual != design["registry_sha256"] or len(seeds) != 50 or len(set(seeds)) != 50
            or design["residual"]["column"] != "fb_open_count"
            or design["stages"]["stage2"][1] != str(prior.END.date())
            or not design.get("attribution")):
        raise ValueError("Changed residual attribution register")
    table = pd.read_csv(registry, keep_default_na=False, dtype=str).set_index("code", verify_integrity=True)
    if table.at[REF, "role"] != "baseline" or table.at[ORDINAL, "role"] != "order_identity":
        raise ValueError("Invalid reference registration")
    for code, seed in zip(CODES, ["", *map(str, seeds)], strict=True):
        for suffix, role in (("", "permutation" if seed else "replication"),
                             ("_TIE", "within_head_ties"), ("_FUSED", "fused_ties"), ("_FIX", "fixed")):
            row = table.loc[code+suffix]
            if (row["base"], row["role"], row["seed"]) != (REAL, role, seed):
                raise ValueError("Mismatched permutation seed or role")


def _read(stage, code):
    return pd.read_parquet(OUT/"private/accounts/daily"/stage/"S0"/f"{code}.parquet", columns=FIELDS)


def _return(frame, *, carry=False):
    """Compound the actual daily returns, including the first session after carry."""
    start = 0
    if carry:
        positions = np.flatnonzero(frame.trade_date.dt.year.eq(2025))
        if not len(positions) or positions[0] == 0 or positions[-1] != len(frame)-1:
            raise ValueError("Missing prior close or incorrect carry period")
        start = positions[0]
    base = frame.total_asset.iloc[start-1] if start else prior.INITIAL
    ratio = float(frame.total_asset.iloc[-1] / base - 1)
    change = np.expm1(np.log1p(frame.daily_return.iloc[start:].to_numpy()).sum())
    np.testing.assert_allclose(change, ratio, rtol=1e-11, atol=1.e-13)
    return ratio


def _calendars():
    calendars = {}
    for stage in ("stage1", "reset_2025", "stage2"):
        base = _read(stage, REF)
        dates = pd.DatetimeIndex(base.trade_date)
        if stage == "reset_2025":
            first = calendars["stage1"]
            expected = first[first.year == 2025]
        else:
            lo, hi = prior.PERIODS[stage]
            if (set(dates.year) != set(range(lo, hi+1)) or dates.tz is not None
                    or not dates.normalize().equals(dates)
                    or (stage == "stage2" and dates.max() != prior.END)):
                raise ValueError("Unexpected valuation period")
            expected = dates
        prior._validate(base, expected)
        pd.testing.assert_frame_equal(
            base.reset_index(drop=True), _read(stage, ORDINAL).reset_index(drop=True), check_exact=True
        )
        calendars[stage] = dates
    return calendars


def _returns(code, calendars):
    values = {}
    for stage, dates in calendars.items():
        frame = _read(stage, code)
        prior._validate(frame, dates)
        values[stage] = _return(frame)
        if stage == "stage1":
            values["2025"] = _return(frame, carry=True)
    return values


def _decompose(code, period, ref, tie, fused, fixed, native):
    return {
        "code": code, "period": period, "ref_return": ref, "tie_return": tie,
        "fused_return": fused, "fixed_return": fixed, "native_return": native,
        "ties": tie-ref, "selection": fixed-tie, "risk": native-fixed,
        "total": native-ref, "fused_only": fused-ref,
    }


def _summary(detail):
    """Descriptive null distributions. Components of one path share the same seed."""
    result = []
    if set(detail.period) != set(PERIODS):
        raise ValueError("Incomplete attribution windows")
    for period in PERIODS:
        table = detail.loc[detail.period.eq(period)].drop(columns="period").set_index("code", verify_integrity=True)
        if set(table.index) != set(CODES) or not np.isfinite(table.to_numpy()).all():
            raise ValueError("Expected all 50 paired paths and the observed replay")
        np.testing.assert_allclose(table.ties+table.selection+table.risk, table.total,
                                   atol=1.e-12, rtol=1.e-12)
        for key in COMPONENTS:
            point = table.at[REAL, key]
            null = table.loc[list(CODES[1:]), key].to_numpy()
            q25, median, q75 = np.quantile(null, [.25, .5, .75])
            result.append({"period": period, "component": key, "observed": point,
                           "n_null": len(null), "mean": null.mean(), "q25": q25, "median": median,
                           "q75": q75, "iqr": q75-q25, "minimum": null.min(), "maximum": null.max(),
                           "percentile": 100.*(null < point).mean(),
                           "observed_minus_mean": point-null.mean()})
    return pd.DataFrame(result)


def run():
    """Return the 204 path-period rows and the 20 component null summaries."""
    _check_design()
    calendars = _calendars()
    baseline = _returns(REF, calendars)
    rows = []
    for code in CODES:
        paths = [_returns(code+suffix, calendars) for suffix in ("_TIE", "_FUSED", "_FIX", "")]
        for period in PERIODS:
            rows.append(_decompose(code, period, baseline[period], *(x[period] for x in paths)))
    detail = pd.DataFrame(rows)
    summary = _summary(detail)
    for name, table in (("attribution", detail), ("attribution_null", summary)):
        write_text(OUT/f"{name}.csv", table.to_csv(index=False))
    return detail, summary


if __name__ == "__main__":
    run()
