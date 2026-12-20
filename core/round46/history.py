"""Compare prior accounts on a common horizon, without training or replaying a book.

Archived daily rows carry their original positions through the cutoff. In particular
the comparison neither liquidates positions artificially nor uses November returns.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from core.paths import PROJECT_ROOT, RESULT_ROOT
from core.round27.io import write_json, write_text
from core.round44 import stats

OUT = RESULT_ROOT / "round46"
PUBLIC = RESULT_ROOT / "round45"
ARCHIVE = PROJECT_ROOT.parent.parent / "result"
OLD_REF = "R34_E0_R7V1"
HHI, TURN = "scaled_hhi_pre_five", "add_turn_p5_five"
SOURCES = {OLD_REF: "round35_r7_v1", HHI: "round38_factor_v3", TURN: "round38_factor_v3_extension"}
PREVIOUS = (stats.REF, "RESID_LINEAR", "R45_HF_W05")
FEE = "S0_R7_ORIGINAL"
PHASES = {
    "stage1": ("stage1_2018_2025", pd.Timestamp("2025-12-31")),
    "stage2": ("stage2_2026_0101_1130", stats.END),
}
METRICS = ("sharpe", "cagr", "max_dd", "net_return")
RESET = ("reset_wins", "reset_losses", "reset_ties")
FIELDS = ["code", "period", *METRICS, "delta_return", *RESET, "changed_days"]
YEARS = tuple(range(2018, 2026))


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path):
    return pd.read_csv(path, float_precision="round_trip")


def _one(df, **where):
    for col, value in where.items():
        df = df.loc[df[col].eq(value)]
    _check(len(df) == 1, "Missing or ambiguous historical record")
    return df.iloc[0]


def _close(a, b):
    _check(np.isclose(a, b, rtol=1e-12, atol=1e-12), "Historical accounting mismatch")


def _verified(path, metadata):
    checksum = _sha(path)
    _check(
        checksum == metadata["sha256"] and path.stat().st_size == metadata["bytes"],
        "Ledger hash or size mismatch",
    )
    _check(pq.ParquetFile(path).metadata.num_rows == metadata["rows"], "Ledger row count mismatch")
    return checksum


def _book(folder, stage, code, version, *, summary_hash=None):
    location = folder / stage / "books" / FEE / code
    raw = (location / "summary.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if summary_hash is not None:
        _check(digest == summary_hash, "Historical summary digest mismatch")
    doc = json.loads(raw)
    _check(
        doc["experiment_id"] == code
        and doc["stage"] == stage
        and doc["fee"] == FEE
        and doc["primary_comparator_id"] == OLD_REF
        and doc["data_version"] == version
        and doc["status"] == "COMPLETE"
        and doc["initial_nav"] == stats.INITIAL,
        "Wrong historical account",
    )
    nav = _verified(location / "nav.parquet", doc["books"]["nav.parquet"])
    return location, doc, {"nav_sha256": nav, "summary_sha256": digest}


def _daily(path, end):
    return pd.read_parquet(
        path / "nav.parquet",
        columns=["trade_date", "total_asset", "daily_return"],
        filters=[("trade_date", "<=", end)],
    )


def _performance(frame, calendar):
    dates = pd.DatetimeIndex(frame.trade_date)
    _check(
        dates.equals(calendar)
        and dates.is_unique
        and dates.is_monotonic_increasing
        and len(dates) > 1,
        "Unpaired daily calendar",
    )
    nav = frame.total_asset.to_numpy(float)
    daily = frame.daily_return.to_numpy(float)
    _check(
        nav[0] == stats.INITIAL
        and np.isfinite(nav).all()
        and (nav > 0).all()
        and np.array_equal(daily, nav / np.r_[stats.INITIAL, nav[:-1]] - 1),
        "Daily ledger arithmetic mismatch",
    )
    elapsed = (dates[-1] - dates[0]).days
    ratio = nav[-1] / stats.INITIAL
    return {
        "net_return": ratio - 1,
        "cagr": ratio ** (365.25 / elapsed) - 1,
        "sharpe": stats._daily_sr(daily) * stats.ANNUAL,
        "max_dd": float(np.max(1 - nav / np.maximum.accumulate(nav))),
    }


def _plans(frame):
    keys = ["signal_date", "selection_rank"]
    _check(
        not frame.duplicated(keys).any()
        and not frame.isna().any().any()
        and frame.selection_rank.isin([1, 2]).all()
        and frame.groupby("signal_date").allocation_multiplier.nunique().eq(1).all(),
        "Invalid dated plan",
    )
    order = frame.pivot(index="signal_date", columns="selection_rank", values="instrument_id")
    order = order.reindex(columns=[1, 2])
    _check(order[1].notna().all(), "Missing first rank")
    order["weight"] = frame.groupby("signal_date").allocation_multiplier.first()
    return order


def _active_changes(base, trial):
    index = base.index.union(trial.index)
    left, right = [f.reindex(index).fillna({1: "", 2: "", "weight": 0.0}) for f in (base, trial)]
    changed = left[[1, 2]] != right[[1, 2]]
    return {
        "active_order_days": int(changed.any(axis=1).sum()),
        "active_first_rank_days": int(changed[1].sum()),
        "active_second_rank_days": int(changed[2].sum()),
        "active_risk_days": int((left.weight != right.weight).sum()),
        "active_union_days": len(index),
    }


def _outcomes(values):
    deltas = np.asarray(values, dtype=float)
    _check(len(deltas) == 8 and np.isfinite(deltas).all(), "Incomplete reset history")
    wins, losses = int((deltas > stats.TIE).sum()), int((deltas < -stats.TIE).sum())
    return dict(zip(RESET, [wins, losses, 8 - wins - losses], strict=True))


def _resets(version, public, records, audit):
    """Verify the eight independent starts against both R35 and the published reference."""
    changes = {code: [] for code in (HHI, TURN)}
    for year in YEARS:
        stage = f"reset_{year}"
        annual = {}
        for code in SOURCES:
            row = _one(records, stage=stage, code=code)
            path, doc, receipt = _book(
                ARCHIVE / SOURCES[HHI], stage, code, version, summary_hash=row.book_sha
            )
            day = _daily(path, pd.Timestamp(f"{year}-12-31"))
            if code == OLD_REF:
                calendar = pd.DatetimeIndex(day.trade_date)
                _check(set(calendar.year) == {year}, "Incorrect reset year")
                _, _, original = _book(ARCHIVE / SOURCES[OLD_REF], f"year_{year}", code, version)
                _check(receipt["nav_sha256"] == original["nav_sha256"], "Reference reset drift")
            result = _performance(day, calendar)["net_return"]
            _close(result, row.net_return)
            _close(doc["total_return"], result)
            if code == OLD_REF:
                reference = result
                _close(reference, _one(public, year=year, code=stats.REF, fee="S0").net_return)
            else:
                changes[code].append(result - reference)
            _close(row.baseline_return, reference)
            annual[code] = receipt | {"net_return": result}
        audit["reset_receipts"][year] = annual
    return {code: _outcomes(delta) for code, delta in changes.items()}


def _public_rows(paired, resets, changes):
    rows = []
    for code in PREVIOUS:
        for period in PHASES:
            item = _one(paired, period=period, code=code, fee="S0")
            reference = _one(paired, period=period, code=stats.REF, fee="S0")
            _close(item.net_return - reference.net_return, item.delta_return)
            years = YEARS if period == "stage1" else [2026]
            changed = 0
            if code != stats.REF:
                for year in years:
                    r = _one(changes, code=code, year=year)
                    _check(
                        0 <= r.changed_order <= r.days and r.changed_order == int(r.changed_order),
                        "Invalid pre-risk order count",
                    )
                    changed += int(r.changed_order)
            row = {k: item[k] for k in ["code", "period", *METRICS, "delta_return"]}
            if period == "stage1":
                tally = _outcomes(
                    [_one(resets, year=y, code=code, fee="S0").delta_return for y in years]
                )
                _check(
                    all(item[k] == v for k, v in tally.items()), "Published reset count mismatch"
                )
                row.update(tally)
            rows.append(row | {"changed_days": changed})
    return rows


def run():
    """Only aggregated results, ledger hashes and provenance leave the archived inputs."""
    inputs = {
        "paired": PUBLIC / "paired.csv",
        "resets": PUBLIC / "resets.csv",
        "residual_changes": PUBLIC / "residual_changes.csv",
        "hf_changes": PUBLIC / "hf_changes.csv",
        "verification": PUBLIC / "verification.json",
        "reference_parity": ARCHIVE / SOURCES[OLD_REF] / "audit/e0_parity.json",
        "reset_registry": ARCHIVE / SOURCES[HHI] / "reset_yearly.csv",
    }
    for code in (HHI, TURN):
        for kind in ("accounts", "changes"):
            inputs[f"{code}_{kind}"] = ARCHIVE / SOURCES[code] / (kind + ".csv")
    audit = {
        "source_sha256": {k: _sha(v) for k, v in inputs.items()},
        "sources": {"round45": list(PREVIOUS), "round38": [HHI], "round38_extension": [TURN]},
        "cutoff": str(stats.END.date()),
        "fee": FEE,
        "new_accounts": 0,
        "method": "Full-file hashes authenticate archived bytes. Read daily NAV through the cutoff with no terminal liquidation. All annual resets use fresh cash. Positive drawdown is a loss magnitude.",
        "changes": "changed_days counts published pre-risk ordered Top2 differences. R38 phase two has only a through-November aggregate, so its pre-risk count is missing. Active-plan differences below are a separate measure based on nonzero allocations, with signals strictly before the final July valuation.",
        "identity_limit": "Historical strategy summary input hashes are shared reference inputs. Candidate verification uses account registries, NAV and plans. It does not certify a newly fitted model.",
        "receipts": {},
        "reset_receipts": {},
    }
    version = json.loads(inputs["verification"].read_text())["data_version"]
    audit["data_version"] = version
    parity = json.loads(inputs["reference_parity"].read_text())
    paired, resets, registry = [_read(inputs[k]) for k in ("paired", "resets", "reset_registry")]
    changes = pd.concat([_read(inputs[k]) for k in ("residual_changes", "hf_changes")])
    rows = _public_rows(paired, resets, changes)
    tallies = _resets(version, resets, registry, audit)
    for period, (stage, end) in PHASES.items():
        published = _one(paired, code=stats.REF, period=period, fee="S0")
        receipts = {}
        for code, folder in SOURCES.items():
            registration = (
                None
                if code == OLD_REF
                else _one(_read(inputs[f"{code}_accounts"]), stage=stage, fee=FEE, code=code)
            )
            path, doc, evidence = _book(
                ARCHIVE / folder,
                stage,
                code,
                version,
                summary_hash=None if registration is None else registration.book_sha,
            )
            if code == OLD_REF:
                match = parity[f"{stage}/{FEE}"]
                _check(
                    match["status"] == "EXACT" and match["nav_sha256"] == evidence["nav_sha256"],
                    "Original reference digest mismatch",
                )
            else:
                _check(
                    registration.nav_sha == evidence["nav_sha256"]
                    and registration.book_key == doc["book_key"],
                    "Candidate ledger binding mismatch",
                )
            evidence["plans_sha256"] = _verified(
                path / "plans.parquet", doc["books"]["plans.parquet"]
            )
            day = _daily(path, end)
            plan = _plans(
                pd.read_parquet(
                    path / "plans.parquet",
                    columns=[
                        "signal_date",
                        "selection_rank",
                        "instrument_id",
                        "allocation_multiplier",
                    ],
                    filters=[("signal_date", "<", stats.END)],
                )
            )
            if code == OLD_REF:
                calendar = pd.DatetimeIndex(day.trade_date)
                _check(
                    len(calendar) == published.n
                    and str(calendar.min().date()) == published.start
                    and calendar.max() == end == pd.Timestamp(published.end),
                    "Reference daily horizon mismatch",
                )
                base_plan = plan
                reference = day.total_asset.to_numpy()
            stats_row = _performance(day, calendar)
            if code == OLD_REF:
                for k in METRICS:
                    _close(stats_row[k], published[k])
            else:
                row = {
                    "code": code,
                    "period": period,
                    **stats_row,
                    "delta_return": stats_row["net_return"] - published.net_return,
                }
                if period == "stage1":
                    record = _one(_read(inputs[f"{code}_changes"]), code=code, stage=stage)
                    _check(
                        0 <= record.ordered_changes <= record.eligible_days, "Invalid order counts"
                    )
                    row.update(tallies[code], changed_days=int(record.ordered_changes))
                rows.append(row)
            if period == "stage1":
                check_stage = "reset_control_full_screen"
                check = _one(registry, stage=check_stage, code=code)
                _, control_doc, control = _book(
                    ARCHIVE / SOURCES[HHI], check_stage, code, version, summary_hash=check.book_sha
                )
                _check(
                    control["nav_sha256"] == evidence["nav_sha256"]
                    and control_doc["books"]["plans.parquet"]["sha256"] == evidence["plans_sha256"],
                    "Continuous control differs from the archived strategy",
                )
                evidence["full_screen_control_verified"] = True
            receipts[code] = (
                evidence
                | _active_changes(base_plan, plan)
                | {
                    "sessions": len(day),
                    "different_nav_days": int((day.total_asset.to_numpy() != reference).sum()),
                    "different_daily_return_days": int(
                        (
                            np.abs(
                                day.daily_return.to_numpy()
                                - (reference / np.r_[stats.INITIAL, reference[:-1]] - 1)
                            )
                            > stats.TIE
                        ).sum()
                    ),
                }
            )
        audit["receipts"][period] = receipts
    table = pd.DataFrame(rows, columns=FIELDS)
    table[[*RESET, "changed_days"]] = table[[*RESET, "changed_days"]].astype("Int64")
    write_text(OUT / "history.csv", table.to_csv(index=False))
    write_json(OUT / "history_audit.json", audit)
    return table


if __name__ == "__main__":
    print(run().to_string(index=False))
