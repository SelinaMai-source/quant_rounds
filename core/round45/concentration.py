"""Post-replay diagnostics of matched S0 daily log growth.

All deltas are log changes in relative wealth, in natural units. A paired
deletion subtracts the contribution from both paths on an observed date.
It neither regenerates a trade nor simulates a modified portfolio. The
cross-permutation comparison deletes the same observed dates from each draw.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from core.round27.io import write_text
from core.round44 import stats as prior
from core.round45 import protocol as p

STAGES = {2025: "stage1", 2026: "stage2"}
FAMILIES = {base: tuple(p.nulls(base)) for base in p.SEEDS}
CODES = (p.REF, *(code for base, draws in FAMILIES.items() for code in (base, *draws)))
FIELDS = ["trade_date", "total_asset", "daily_return", "trades", "wins"]
# Changes below this bound are usually floating-point artifacts from NAV division.
EPS = 1e-12


def _receipts():
    design = json.loads(p.LOCK.read_bytes())
    p.require(
        p.sha(p.REG) == design["registry_sha256"]
        and p.REG.read_bytes() == p.registry().to_csv(index=False).encode()
        and design["residual"]["seeds"] == p.RS
        and design["third_head"]["null_seeds"] == p.HS,
        "Changed permutation register",
    )
    tables = []
    for name in ("residual", "hf"):
        frame = pd.read_csv(p.OUT / f"{name}_receipts.csv", dtype=str, keep_default_na=False)
        frame = frame.loc[
            frame.stage.isin(STAGES.values()) & frame.fee.eq("S0") & frame.code.isin(CODES)
        ]
        p.require(
            frame.code.str.startswith("R45_HF_").eq(name == "hf").all(),
            "Unexpected receipt family",
        )
        tables.append(frame)
    receipts = pd.concat(tables, ignore_index=True).set_index(
        ["stage", "code"], verify_integrity=True
    )
    p.require(
        set(receipts.index) == {(stage, code) for stage in STAGES.values() for code in CODES}
        and receipts.domain.nunique() == 1
        and receipts.daily_sha256.str.fullmatch("[0-9a-f]{64}").all(),
        "Missing or inconsistent S0 receipts",
    )
    return receipts.daily_sha256


def _book(stage, code, expected):
    path = p.WORK / "accounts" / "daily" / stage / "S0" / f"{code}.parquet"
    p.require(p.sha(path) == expected, "Daily ledger hash mismatch")
    frame = pd.read_parquet(path, columns=FIELDS)
    frame["trade_date"] = pd.to_datetime(frame.trade_date, errors="raise")
    return frame


def _year_logs(day, dates, year):
    """Validate the whole phase before slicing. Carry retains the first session's P&L."""
    prior._validate(day, dates)
    rows = day.trade_date.dt.year.eq(year)
    p.require(rows.any(), "Missing analysis year")
    i = int(np.flatnonzero(rows)[0])
    p.require(
        (i > 0 and day.trade_date.iloc[i - 1].year == 2024) if year == 2025 else i == 0,
        "Incorrect annual opening balance",
    )
    anchor = day.total_asset.iloc[i - 1] if i else prior.INITIAL
    current = day.loc[rows]
    logs = np.log1p(current.daily_return.to_numpy(dtype=float))
    p.require(
        np.isfinite(logs).all()
        and math.isclose(
            math.fsum(logs),
            math.log(current.total_asset.iloc[-1] / anchor),
            abs_tol=1e-11,
            rel_tol=1e-11,
        ),
        "Log returns do not reconcile to NAV",
    )
    return pd.Series(logs, index=pd.DatetimeIndex(current.trade_date))


def _deltas(year, receipts):
    stage = STAGES[year]
    logs = {}
    for code in CODES:
        day = _book(stage, code, receipts.at[(stage, code)])
        if code == p.REF:
            dates = pd.DatetimeIndex(day.trade_date)
            first, last = prior.PERIODS[stage]
            p.require(
                dates.tz is None
                and dates.equals(dates.normalize())
                and set(dates.year) == set(range(first, last + 1))
                and dates[-1] == (pd.Timestamp("2025-12-31") if year == 2025 else p.CUT),
                "Unexpected phase calendar",
            )
        logs[code] = _year_logs(day, dates, year)
    matrix = pd.DataFrame(logs)
    return matrix.drop(columns=p.REF).sub(matrix[p.REF], axis=0)


def _positive_dates(values):
    # A stable descending sort resolves equal gains to the earliest trading day.
    return values.loc[values > EPS].sort_values(ascending=False, kind="stable").head(3)


def _row(code, year, values):
    top = _positive_dates(values)
    best = float(top.iloc[0]) if len(top) else 0.0
    total = math.fsum(values)
    top3 = math.fsum(top)
    positive = values > EPS
    negative = values < -EPS
    neutral = ~(positive | negative)
    return {
        "code": code,
        "year": year,
        "n": len(values),
        "log_delta": total,
        "best_date": str(top.index[0].date()) if len(top) else "",
        "best_day": best,
        "top3": top3,
        "ex_best": total - best,
        "ex_top3": total - top3,
        "positive_days": int(positive.sum()),
        "negative_days": int(negative.sum()),
        "positive_log": math.fsum(values.loc[positive]),
        "negative_log": math.fsum(values.loc[negative]),
        "roundoff_log": math.fsum(values.loc[neutral]),
        "top3_dates": "|".join(str(d.date()) for d in top.index),
        "top3_days": len(top),
        "top3_share_positive": top3 / math.fsum(values.loc[positive]) if len(top) else np.nan,
    }


def _summarize(year, matrix, families):
    dates = matrix.index
    expected = [code for base, draws in families.items() for code in (base, *draws)]
    p.require(
        isinstance(dates, pd.DatetimeIndex)
        and dates.is_monotonic_increasing
        and dates.is_unique
        and len(dates) > 0
        and (dates.year == year).all()
        and all(len(draws) > 0 for draws in families.values())
        and len(set(expected)) == len(expected)
        and matrix.columns.is_unique
        and set(matrix) == set(expected)
        and np.isfinite(matrix.to_numpy(dtype=float)).all(),
        "Incomplete or unmatched daily paths",
    )
    rows = []
    for base, draws in families.items():
        top = _positive_dates(matrix[base])
        group = {c: _row(c, year, matrix[c]) for c in (base, *draws)}
        if len(top):
            date = top.index[0]
            values = matrix.loc[date, list(draws)].to_numpy()
            best_date = group[base]["best_date"]
            shared = sum(group[c]["best_date"] == best_date for c in draws)
            positive = int((values > EPS).sum())
            median = float(np.median(values))
        else:
            shared = positive = 0
            median = np.nan
        for code, row in group.items():
            on_best = float(matrix.at[top.index[0], code]) if len(top) else 0.0
            on_top3 = math.fsum(matrix.loc[top.index, code])
            row.update(
                family=base,
                is_null=code != base,
                n_null=len(draws),
                observed_best_date=group[base]["best_date"],
                nulls_same_best=shared,
                nulls_positive_on_best=positive,
                null_median_on_best=median,
                on_observed_best=on_best,
                ex_observed_best=row["log_delta"] - on_best,
                ex_observed_top3=row["log_delta"] - on_top3,
            )
        for column in ("log_delta", "ex_observed_best", "ex_observed_top3"):
            null = np.array([group[c][column] for c in draws])
            center = float(np.median(null))
            for row in group.values():
                row["null_median_" + column] = center
                row["minus_null_median_" + column] = row[column] - center
        rows.extend(group.values())
    return rows


def run():
    """Read only verified annual slices and emit an aggregate, descriptive table."""
    receipts = _receipts()
    rows = []
    for year in STAGES:
        rows.extend(_summarize(year, _deltas(year, receipts), FAMILIES))
    result = pd.DataFrame(rows)
    write_text(p.OUT / "concentration.csv", result.to_csv(index=False))
    return result


if __name__ == "__main__":
    run()
