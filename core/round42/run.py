"""Separate development freeze from historical inference. Use --external-factor-dir only."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from core.round40.contract import KEY, PANEL, digest, read, require, save
from core.round41.development import START, panel

from . import signals
from .external import load
from .registry import MANIFEST, OUT, PRIVATE, verify

LOCK = OUT / "development_lock.json"


def develop(spec, directory):
    require(
        not LOCK.exists() and not (PRIVATE / "accounts").exists(), "Development already closed"
    )
    keys = panel().index
    x = load(directory, spec["external"], keys)
    print("Loaded development", x.shape, flush=True)
    plans = signals.develop(x, OUT)
    lock = {
        "manifest_sha256": digest(MANIFEST),
        "locked_utc": datetime.now(UTC).isoformat(),
        "plans": {
            c: {"status": v["status"], "selected": v["selected"]} for c, v in plans.items()
        },
        "input_keys": len(x),
        "input_last_day": str(keys.get_level_values(0).max().date()),
        "nonmissing": x.count().to_dict(),
        "artifacts": {
            k: digest(OUT / k) for k in ["ab_diagnostics.json", "private/ab_model.json"]
        },
    }
    save(LOCK, lock)
    print("Development locked", digest(LOCK), lock["plans"], flush=True)


def restore(spec, directory):
    """Rebuild the untracked model without replacing any pre-registered decision."""
    lock = read(LOCK)
    require(lock["manifest_sha256"] == digest(MANIFEST), "Manifest mismatch")
    PRIVATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    raw = load(directory, spec["external"], panel().index)
    with TemporaryDirectory(dir=PRIVATE) as tmp:
        work = Path(tmp)
        signals.develop(raw, work)
        for path, expected in lock["artifacts"].items():
            require(
                digest(work / path) == expected, "Frozen development artifact did not reproduce"
            )
        target = PRIVATE / "ab_model.json"
        if not target.exists():
            (work / "private/ab_model.json").replace(target)
    authorize()
    print("Model and screening receipt match the development lock.")


def authorize():
    lock = read(LOCK)
    require(
        lock["manifest_sha256"] == digest(MANIFEST)
        and all(digest(OUT / k) == h for k, h in lock["artifacts"].items()),
        "Decision or development model changed",
    )
    return lock


def _coverage(values, spec):
    daily = pd.read_parquet(
        PANEL,
        columns=["trade_date", KEY[1]],
        filters=[
            ("trade_date", ">=", START),
            ("trade_date", "<=", pd.Timestamp(spec["last_r7_signal"])),
        ],
    )
    keys = (
        daily.rename(columns={"trade_date": KEY[0]}).set_index(KEY, verify_integrity=True).index
    )
    data = values.reindex(keys)
    missing = ~keys.isin(values.index)
    rows = []
    for year, sub in data.groupby(level_year := data.index.get_level_values(0).year):
        rows.append(
            {
                "year": year,
                "candidate_rows": len(sub),
                "absent_keys": int(missing[level_year == year].sum()),
                "complete_rows": int(sub.notna().all(axis=1).sum()),
                **sub.count().to_dict(),
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "coverage.csv", index=False)
    require(not missing.any(), "Unmapped keys in candidate panel")


def replay(spec, directory, mode):
    lock = authorize()
    values = load(directory, spec["external"])
    print("Verified full panel", values.shape, flush=True)
    if mode == "sleeve":
        _coverage(values, spec)
        from .sleeve import run

        results = run(values, OUT)
        save(OUT / "sleeve_audit.json", results)
    else:
        from .native import run

        x = pd.read_parquet(
            PANEL,
            columns=["trade_date", "instrument_id", "next1_date"],
            filters=[
                ("trade_date", ">=", START),
                ("trade_date", "<=", pd.Timestamp(spec["last_r7_signal"])),
            ],
        )
        x = (
            x.rename(columns={"trade_date": KEY[0]})
            .set_index(KEY, verify_integrity=True)
            .sort_index()
        )
        raw = values.reindex(x.index)
        del values
        require(
            np.array_equal(
                raw.loc[panel().index].count().to_numpy(), list(lock["nonmissing"].values())
            ),
            "Development coverage changed",
        )
        run(spec, lock, x, raw)
    require(authorize() == lock, "Changed after replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["develop", "native", "sleeve", "restore"])
    parser.add_argument("--external-factor-dir", type=Path, required=True)
    args = parser.parse_args()
    spec = verify()
    if args.stage == "develop":
        develop(spec, args.external_factor_dir)
    elif args.stage == "restore":
        restore(spec, args.external_factor_dir)
    else:
        replay(spec, args.external_factor_dir, args.stage)
