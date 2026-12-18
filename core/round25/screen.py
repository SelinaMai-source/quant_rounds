"""Blind, one-way panel import. Selection sees only mature development dates."""

from __future__ import annotations

import argparse
import json
import re
import stat
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .common import CUT, DATA, E0, HEADS, KEY, MAN, OUT, PRIV, ROOT, dump, fingerprint

COLUMNS = ["date", "instrument_id", "value"]
GROUPS = MAN["external_gate"]["groups"]
YEARS = list(range(2018, 2024))


def readonly(p):
    if p.is_symlink() or not p.is_file() or stat.S_IMODE(p.stat().st_mode) & 0o222:
        raise ValueError("External input must be a non-symlink read-only regular file")
    return p


def catalog(root):
    if root.is_symlink():
        raise ValueError("Unexpected symlink")
    seen = set()
    groups = {}
    for group in GROUPS:
        directory = root / group
        if directory.is_symlink():
            raise ValueError("Unexpected symlink")
        manifest = json.loads(readonly(directory / "manifest.json").read_text())
        if not isinstance(manifest, list):
            raise TypeError("A list of value hashes is required")
        groups[group] = {}
        for item in manifest:
            if (
                not isinstance(item, dict)
                or set(item) != {"factor_id", "sha256"}
                or not all(
                    isinstance(k, str) and re.fullmatch(r"[0-9a-f]{64}", k)
                    for k in item.values()
                )
            ):
                raise ValueError("Unexpected manifest")
            key = item["factor_id"]
            if key in seen:
                raise ValueError("Repeated identifier")
            file = readonly(directory / (key + ".parquet"))
            if fingerprint(file) != item["sha256"] or pq.read_schema(file).names != COLUMNS:
                raise ValueError("Schema or digest mismatch")
            seen.add(key)
            groups[group][key] = (file, item["sha256"])
        if {p.name for p in directory.iterdir()} != {
            "manifest.json",
            *(k + ".parquet" for k in groups[group]),
        }:
            raise ValueError("Unregistered file in delivery")
    return groups


def read_series(item, *, development):
    path, expected = item
    # Hash checking covers all bytes. Only eligible dates are decoded before freeze.
    date_type = pq.read_schema(readonly(path)).field("date").type
    if not pa.types.is_date(date_type) and not pa.types.is_timestamp(date_type):
        raise ValueError("Expected native parquet dates or timestamps")
    stop = CUT.date() if pa.types.is_date(date_type) else CUT
    where = [("date", "<=", stop)] if development else None
    frame = pd.read_parquet(readonly(path), columns=COLUMNS, filters=where).rename(
        columns={"date": "trade_date"}
    )
    if fingerprint(path) != expected:
        raise ValueError("Input changed")
    dates = pd.to_datetime(frame.trade_date)
    if (
        dates.dt.tz is not None
        or not dates.equals(dates.dt.normalize())
        or frame[KEY].isna().any().any()
        or (development and dates.gt(CUT).any())
        or not pd.api.types.is_numeric_dtype(frame.value)
        or np.isinf(frame.value).any()
    ):
        raise ValueError("Invalid value, date or key")
    frame["trade_date"] = dates
    return frame.set_index(KEY, verify_integrity=True).value.astype(float)


def inputs():
    # Read only observed rows through the cutoff, separately from the account inputs.
    past = [("trade_date", "<=", CUT)]
    fields = list(HEADS[0].features)
    labels = pd.read_parquet(
        DATA / "five_candidate.parquet",
        columns=KEY + fields + ["label_exit_rule_net", "actual_exit_date"],
        filters=past + [("actual_exit_date", "<=", CUT)],
    ).set_index(KEY, verify_integrity=True)
    states = pd.read_parquet(PRIV / "market.parquet", columns=["tradable"], filters=past)
    base = (
        pd.read_parquet(E0 / "predictions.parquet", filters=[("signal_date", "<=", CUT)])
        .rename(columns={"signal_date": "trade_date"})
        .set_index(KEY, verify_integrity=True)
    )
    dev = base.join(labels).join(states).sort_index()
    dev = dev[
        dev.actual_exit_date.le(CUT) & dev.tradable.eq(True) & dev.label_exit_rule_net.notna()
    ].copy()
    dev["residual"] = dev.label_exit_rule_net - dev.score
    dev["calibrated"] = np.nan
    year = dev.index.get_level_values(0).year
    for y in YEARS[1:]:
        mature = (year < y) & dev.actual_exit_date.lt(pd.Timestamp(y, 1, 1))
        if mature.sum() > 1:
            fit = np.polyfit(
                dev.loc[mature, "score"], dev.loc[mature, "label_exit_rule_net"], deg=1
            )
            dev.loc[year == y, "calibrated"] = dev.loc[
                year == y, "label_exit_rule_net"
            ] - np.polyval(fit, dev.loc[year == y, "score"])
    return dev


def summarize_corr(frame, name):
    z = frame[["signal", name]].dropna()
    ranked = z.groupby(level=0).rank()
    demean = ranked - ranked.groupby(level=0).transform("mean")
    ss = demean.pow(2).groupby(level=0).sum()
    numerator = (demean.signal * demean[name]).groupby(level=0).sum()
    corr = numerator / np.sqrt(ss.signal * ss[name]).replace(0, np.nan)
    return corr[ranked.groupby(level=0).size().ge(3)].dropna()


def paired_lift(z):
    def top(col):
        return (
            z.reset_index()
            .sort_values(["trade_date", col, "instrument_id"], ascending=[True, False, True])
            .groupby("trade_date")
            .head(2)
            .groupby("trade_date")
            .label_exit_rule_net.mean()
        )

    return top("signal") - top("score")


def inspect_one(group, key, dev, series):
    x = dev.join(series.rename("signal")).dropna(subset=["signal"])
    x = x[
        x.groupby(level=0).signal.transform("size").ge(3)
        & x.groupby(level=0).signal.transform("nunique").gt(1)
    ]
    fields = list(HEADS[0].features)
    corrs = pd.Series({name: summarize_corr(x, name).mean() for name in fields})
    residual = summarize_corr(x, "residual")
    yearly = residual.groupby(residual.index.year).mean().reindex(YEARS)
    lift = paired_lift(x)
    metrics = {
        "group": group,
        "factor_id": key,
        "matched": len(x),
        "residual_days": len(residual),
        "max_abs_spearman": corrs.abs().max(),
        "worst_feature": corrs.abs().idxmax() if corrs.notna().any() else None,
        "mean_residual_rank_ic": residual.mean(),
        "calibrated_rank_ic": summarize_corr(x, "calibrated").mean(),
        "positive_year_share": yearly.gt(0).mean(),
        "top2_lift": lift.mean(),
        **{f"ic_{y}": yearly[y] for y in YEARS},
        **{f"days_{y}": int((residual.index.year == y).sum()) for y in YEARS},
    }
    checks = {
        "correlation": corrs.notna().all() and metrics["max_abs_spearman"] < 0.50,
        "residual": residual.mean() > 0,
        "stability": metrics["positive_year_share"] >= 0.75,
        "top2": lift.mean() > 0,
    }
    return {
        **metrics,
        "status": "PASS" if all(checks.values()) else "FAIL",
        "failures": "|".join(k for k, v in checks.items() if not v),
    }


def composite(groups, passed, index):
    signals = {}
    for group, keys in passed.items():
        if not keys:
            continue
        parts = []
        for key in keys:
            vector = read_series(groups[group][key], development=False).reindex(index)
            parts.append(vector.groupby(level=0).rank(pct=True))
        # All members are required. Never change weights silently on missing inputs.
        signals["external_" + group] = pd.concat(parts, axis=1).mean(axis=1, skipna=False)
    return pd.DataFrame(signals, index=index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-factor-dir", type=Path, required=True)
    parser.add_argument("--structure-attempts", type=int, required=True)
    parser.add_argument("--risk-attempts", type=int, required=True)
    args = parser.parse_args()
    if args.external_factor_dir.resolve().is_relative_to(ROOT):
        raise ValueError("Value transfer directory must be outside this checkout")
    groups = catalog(args.external_factor_dir)
    counts = {"structure": args.structure_attempts, "risk": args.risk_attempts}
    if any(counts[g] < len(rows) for g, rows in groups.items()):
        raise ValueError("Missing upstream attempts")
    dev = inputs()
    rows = []
    passed = {g: [] for g in GROUPS}
    for group, files in groups.items():
        for key, file in files.items():
            row = inspect_one(group, key, dev, read_series(file, development=True))
            rows.append(row)
            if row["status"] == "PASS":
                passed[group].append(key)
    report = OUT / "external_gate.csv"
    audit = (
        pd.DataFrame(rows)
        if rows
        else pd.DataFrame(columns=["group", "factor_id", "status", "failures"])
    )
    frozen_receipt = OUT / "external_screen.json"
    audit_csv = audit.to_csv(index=False).encode()
    receipt = {
        "screen_sha256": sha256(audit_csv).hexdigest(),
        "counts": counts,
        "passed": passed,
        "cutoff": str(CUT.date()),
        "eligible": len(dev),
        "value_sha256": {
            g: {k: item[1] for k, item in files.items()} for g, files in groups.items()
        },
    }
    if frozen_receipt.exists() and json.loads(frozen_receipt.read_text()) != receipt:
        raise RuntimeError("This external screen is frozen")
    report.write_bytes(audit_csv)
    if not frozen_receipt.exists():
        dump(frozen_receipt, receipt)
    # Each evaluated value is also traceable in the register. Its multiplicity
    # is included in the group count, preventing double-counting the same trial.
    registry = OUT / "multiple_testing_registry.csv"
    r = pd.read_csv(registry).set_index("attempt", verify_integrity=True)
    for g, count in counts.items():
        r.loc[g, ["trials", "status"]] = [
            count,
            "PASS" if passed[g] else ("FAIL" if count else "BLOCKED"),
        ]
    for row in rows:
        r.loc["screen_" + row["factor_id"]] = [
            "screen",
            row["group"] + " development gate. " + (row["failures"] or "All checks passed."),
            row["status"],
            0,
        ]
    r.loc["CHECK_SCREEN_FILTER", "status"] = "PASS"
    r.to_csv(registry)
    if any(passed.values()):
        index = (
            pd.read_parquet(DATA / "five_candidate.parquet", columns=KEY)
            .set_index(KEY, verify_integrity=True)
            .sort_index()
            .index
        )
        v = composite(groups, passed, index)
        v.to_parquet(PRIV / "composite.parquet")
        dump(
            OUT / "composite_audit.json",
            {
                "screen_sha256": receipt["screen_sha256"],
                "n_columns": len(v.columns),
                "finite_share": v.notna().mean().to_dict(),
                "sha256": fingerprint(PRIV / "composite.parquet"),
            },
        )
    print("External screen frozen", len(rows), {g: len(v) for g, v in passed.items()})
