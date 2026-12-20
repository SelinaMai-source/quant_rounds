"""Descriptive comparisons of realized paths. No model fitting or trade selection."""

import numpy as np
import pandas as pd

from core.round44 import native as n
from core.round44.native import REF, require

from . import protocol as p

OLD = n.REPO.parent / "round45_r7_v1_null_audit_and_hf_head/result/round45/private/accounts"
PRIOR = ["RESID_LINEAR", "R45_HF_W05"]


def books(name, stage):
    if name in PRIOR:
        group = "hf" if name == PRIOR[1] else "residual"
        base = n.REPO / "result/round45"
        path = OLD
    else:
        group = next((g for g, members in p.GROUPS.items() if name in members), "hf")
        base = p.OUT
        path = p.WORK / "accounts"
    info = pd.read_csv(base / f"{group}_receipts.csv")
    record = info.set_index(["code", "stage", "fee"]).loc[(name, stage, "S0")]
    daily = path / "daily" / stage / "S0" / (name + ".parquet")
    folder = n._ledger_folder(path, (stage, "S0", name))
    require(
        p.sha(daily) == record.daily_sha256
        and p.sha(folder / "summary.json") == record.summary_sha256,
        "Cross-round source changed",
    )
    require(
        p.sha(folder / "plans.parquet")
        == n.read(folder / "summary.json")["books"]["plans.parquet"]["sha256"],
        "Changed plan receipt",
    )
    plan = pd.read_parquet(folder / "plans.parquet").pivot(
        index="signal_date", columns="selection_rank", values="instrument_id"
    )
    return pd.read_parquet(daily).set_index("trade_date").daily_return, plan


def describe(year, items):
    # Only the frozen baseline is the performance comparator.
    returns = pd.DataFrame({k: day for k, (day, _) in items.items()})
    require(not returns.isna().any().any(), "Calendar mismatch")
    daily = np.log1p(returns[returns.index.year == year])
    excess = daily.sub(daily[REF], axis=0)
    best = excess[PRIOR[0]].nlargest(3).index
    output = []
    plans = {k: s.loc[s.index.year == year] for k, (_, s) in items.items()}
    for code, plan in plans.items():
        row = {
            "code": code,
            "year": year,
            "active_dates": len(plan),
            "total_log_delta": excess[code].sum(),
            "prior_best_three": "|".join(str(v.date()) for v in best),
            "log_delta_on_prior_best_three": excess[code].loc[best].sum(),
            "log_delta_other_dates": excess[code].drop(best).sum(),
        }
        for ref, tag in zip([REF, *PRIOR], ["r7", "open_only", "seven_column"], strict=True):
            old = plans[ref]
            both = old.index.intersection(plan.index)
            row[tag + "_active_mismatch"] = len(plan.index.symmetric_difference(old.index))
            row[tag + "_both_active"] = len(both)
            row[tag + "_rank_changes"] = int(
                (old.loc[both].fillna("") != plan.loc[both].fillna("")).any(axis=1).sum()
            )
        output.append(row)
    return output


def run():
    data = []
    for stage, years in [("stage1", range(2018, 2026)), ("stage2", [2026])]:
        values = {code: books(code, stage) for code in [REF, *PRIOR, *p.NAMES]}
        for year in years:
            data.extend(describe(year, values))
    frame = pd.DataFrame(data)
    frame.to_csv(p.OUT / "path_comparison.csv", index=False)
    return frame
