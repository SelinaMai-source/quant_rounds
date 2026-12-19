"""Run the registered experiments. Raw exports never enter this worktree."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .accounts import anchor, execute, ordered, prepare
from .contract import CODES, COL, FACTORS, OUT, PERIODS, PRIVATE, RISK, require, save, verify
from .external import audit_development, load_external
from .strategies import Risk, inputs, opening, shuffled, strategies
from .target import interception_report


def run(directory, jobs):
    spec = verify()
    x, alpha, panel = inputs()
    ref = ordered(pd.read_parquet(RISK)[COL])
    risk = Risk(panel)
    pd.testing.assert_frame_equal(risk(alpha), ref, check_exact=True)
    print("Verified both heads, fusion and risk", flush=True)
    raw, coverage = load_external(directory, x.index)
    for name in FACTORS:
        detail = coverage["signals"][name]
        locked = spec["external"][name]
        require(
            detail["sha256"] == locked["sha256"]
            and detail["factor_id"] == locked["factor_id"]
            and coverage["manifest_sha256"][detail["group"]] == locked["manifest_sha256"],
            "External hash mismatch",
        )
    save(OUT / "coverage.json", coverage)
    print("Verified external inputs", flush=True)
    prepared = prepare(spec)
    first = anchor(ref)
    events = opening(x, prepared)
    dev = audit_development(raw, alpha, events.tradable)
    save(OUT / "development.json", dev)
    for details in dev["signals"].values():
        require(
            details["max_abs_spearman"] < 0.50 and details["positive_years"] >= 5,
            "Development criteria failed",
        )
    print("Development gates verified", flush=True)

    def process(v):
        return strategies(v, alpha, ref, events, x.actual_exit_date, risk)

    primary, audit = process(raw)
    audit.to_parquet(PRIVATE / "target.parquet", index=False)
    rec = interception_report(
        audit, pd.read_parquet(PRIVATE / "accounts/R7_REF/S0/trades.parquet")
    )
    pd.DataFrame(rec).to_csv(OUT / "interceptions.csv", index=False)
    blank, _ = process(raw * np.nan)
    for code in CODES[:6]:
        pd.testing.assert_frame_equal(
            primary["R7_REF"], blank[code], check_exact=True, check_dtype=False
        )
    placebo = shuffled(raw)
    shuffled_orders, _ = process(placebo)
    perturbed = raw.copy()
    future = raw.index.get_level_values(0) > pd.Timestamp(PERIODS["dev"][1])
    perturbed.loc[future] = -100 * raw.loc[future] + 7
    check, pert_audit = process(perturbed)

    def past(frame):
        return frame.loc[frame.signal_date.le(PERIODS["dev"][1])].reset_index(drop=True)

    pd.testing.assert_frame_equal(past(audit), past(pert_audit), check_exact=True)
    for code in CODES[:6]:
        pd.testing.assert_frame_equal(past(check[code]), past(primary[code]), check_exact=True)
    save(
        OUT / "ordering_checks.json",
        {
            "frozen_blend_rows": len(alpha),
            "clean_risk_rows": len(ref),
            "raw_keys": len(raw),
            "tradable": int(events.tradable.sum()),
            "outage_days": int(raw.isna().all(axis=1).groupby(level=0).all().sum()),
            "shuffled_rows_changed": int((raw != placebo).any(axis=1).sum()),
            "permutation_within_day": True,
            "pre_2024_invariant": True,
            "rank1_orders_and_weight_exact": True,
            "holdout_fixed_q75_q80": audit.loc[
                audit.signal_date.ge("2024-01-01"), ["q75", "q80"]
            ]
            .drop_duplicates()
            .to_dict("records"),
        },
    )
    print("Verified controls, launching native runs", flush=True)
    execute(
        {"accounts": primary, "ALLNAN": blank, "SHUFFLE": shuffled_orders}, events, first, jobs
    )
    require(verify() == spec, "Registration changed")
    print("Completed registered accounts and controls", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--external-factor-dir", type=Path, required=True)
    p.add_argument("--jobs", type=int, choices=range(1, 13), default=8)
    args = p.parse_args()
    run(args.external_factor_dir, args.jobs)
