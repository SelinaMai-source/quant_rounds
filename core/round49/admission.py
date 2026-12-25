"""Condition admission on the paired P1 or P2 parent. No validation data access."""

import sys
import pandas as pd
import numpy as np
from common import (
    BASES,
    END,
    FAMILY,
    FIRST,
    OUT,
    PARAM,
    ROOT,
    TIES,
    TOP,
    YEARS,
    check,
    decision,
    eligible,
    group_metric,
    read,
    seal,
    sha,
)

STATS = ["annual", "dd", "sharpe", "ex1", "ex2", "ex3", "trades"] + [str(y) for y in YEARS]


def stats(frame):
    return {
        **frame[STATS].mean().to_dict(),
        "pass90": int(frame.passed.sum()),
        "dd_count": int((frame.dd >= -0.35).sum()),
        "ex3_count": int((frame.ex3 > 0.10).sum()),
        "annual_p10": frame.annual.quantile(0.10),
        "annual_p90": frame.annual.quantile(0.90),
        "worst_dd": frame.dd.min(),
        "min_ex3": frame.ex3.min(),
    }


def compare(x, y):
    check(x[["batch", "tie"]].equals(y[["batch", "tie"]]), "unpaired schedules")
    a, b = stats(x), stats(y)
    gains = {
        f"delta_{k}": a[k] - b[k]
        for k in ["annual", "dd", "ex1", "ex2", "ex3", "sharpe", "pass90"]
    }
    gains["positive_annual_pairs"] = int((x.annual > y.annual).sum())
    gains["positive_ex3_pairs"] = int((x.ex3 > y.ex3).sum())
    gains["joint_pairs"] = int(
        (
            (x.annual > y.annual)
            & (x.sharpe > y.sharpe)
            & (x.ex3 > y.ex3)
            & (x.dd >= y.dd - 0.01)
        ).sum()
    )
    gates = decision(a, b)
    return {
        **gains,
        "fail": ",".join(k for k in gates if not gates[k]),
        "passed_metrics": all(gates.values()),
    }


def read_results(stage):
    df = pd.read_csv(OUT / f"{stage}_accounts.csv", float_precision="round_trip")
    expected = pd.MultiIndex.from_product([range(3), TIES])
    out = {}
    for k, group in df.groupby("code"):
        x = group.sort_values(["batch", "tie"]).reset_index(drop=True)
        check(
            pd.MultiIndex.from_frame(x[["batch", "tie"]]).equals(expected),
            "incomplete account group",
        )
        check(np.isfinite(x[STATS]).all().all(), "incomplete metrics")
        check((x.passed == ((x.dd >= -0.35) & (x.ex3 > 0.10))).all(), "pass mismatch")
        out[k] = x
    return out


def order(row):
    return (
        -row["pass90"],
        -row["delta_ex3"],
        -row["delta_sharpe"],
        -row["delta_annual"],
        row["code"],
    )


def ranking(data, plans):
    selected = []
    for k, spec in plans.items():
        x = data[k]
        base = "BASE_" + spec["base"]
        c = compare(x, data[base])
        prev = compare(x, data[spec["parent"]])
        qualified = c["passed_metrics"] and prev["passed_metrics"] and spec["clock"] == "close"
        selected.append(
            dict(
                code=k,
                base=base,
                params=PARAM[spec["base"]],
                parent=spec["parent"],
                cols="+".join(spec["features"]),
                dimension=FAMILY[spec["added"]],
                clock=spec["clock"],
                added=spec["added"],
                **stats(x),
                **c,
                immediate_fail=prev["fail"],
                immediate_delta_ex3=prev["delta_ex3"],
                eligible=qualified,
            )
        )
    return sorted(selected, key=order)


def advance(rows, plan, lookup):
    follow = {}
    checks = []
    for k in BASES:
        kept = [r for r in rows if r["base"] == "BASE_" + k and r["eligible"]]
        if not kept:
            continue
        first = kept[0]
        second = next((r for r in kept if r["dimension"] != first["dimension"]), None)
        if second is None:
            continue
        features = plan[first["code"]]["features"]
        extra = second["added"]
        rho = max(abs(lookup[frozenset([extra, old])]) for old in features)
        checks.append(dict(parent=first["code"], addition=extra, rho=rho, admit=eligible(rho)))
        if eligible(rho):
            follow[k + "_FIVE"] = dict(
                base=k,
                parent=first["code"],
                features=features + [extra],
                added=extra,
                clock="close",
            )
    return follow, checks


def reference():
    name = "R7_FS01122_DUAL90_10_CLEAN"
    d = pd.read_parquet(
        TOP / "result/round7" / name / "nav.parquet",
        columns=["trade_date", "total_asset"],
        filters=[("trade_date", ">=", FIRST), ("trade_date", "<=", END)],
    )
    check(len(d) == 1457 and d.trade_date.is_monotonic_increasing, "R7 dates")
    official = (
        pd.read_csv(ROOT / "result/round48/accounts.csv")
        .query("code=='R7_REF' and period=='dev'")
        .iloc[0]
    )
    result = group_metric(d.total_asset.to_numpy()[None, :], d.trade_date).iloc[0].to_dict()
    check(
        abs(result["annual"] - official.cagr) < 1e-10
        and abs(result["dd"] + official.max_dd) < 1e-10,
        "native discrepancy",
    )
    return dict(
        name=name,
        official_sharpe=official.sharpe,
        closed_trades=int(official.trades),
        **{k: v for k, v in result.items() if k != "passed"},
    )


def finalize(mode):
    bases = read_results("base")
    main = read(OUT / "stage1_design.json")
    x = read_results("stage1")
    check(x.keys() == main.keys(), "missing candidates")
    data = bases | x
    summary = []
    for k, p in PARAM.items():
        for tag in ["BASE_" + k, "BASE_AB_" + p]:
            parent = "BASE_" + k
            summary.append(
                dict(
                    code=tag,
                    params=p,
                    base=parent,
                    **stats(data[tag]),
                    **compare(data[tag], data[parent]),
                )
            )
    lookup = {
        frozenset([r.left, r.right]): r.mean_spearman
        for r in pd.read_csv(
            OUT / "correlations.csv", float_precision="round_trip"
        ).itertuples()
    }
    early = ranking(data, main)
    follow, checks = advance(early, main, lookup)
    seal(OUT / "stage2_design.json", follow)
    seal(OUT / "stage2_correlation.json", checks)
    pd.DataFrame(summary).to_csv(OUT / "base_summary.csv", index=False)
    pd.DataFrame(early).to_csv(OUT / "stage1_summary.csv", index=False)
    if mode == "stage1":
        print("Step two", follow)
        return
    if follow:
        more = read_results("stage2")
        check(more.keys() == follow.keys(), "missing fifth steps")
        data.update(more)
    reviews = ranking(data, main | follow)
    winners = [r["code"] for r in reviews if r["eligible"]][:3]
    for r in reviews:
        r["decision"] = "APPROVED_FOR_VALIDATION" if r["code"] in winners else "STOPPED_AT_DEV"
    pd.DataFrame(reviews).to_csv(OUT / "comparisons.csv", index=False)
    pd.concat(
        [
            d.groupby(["code", "batch"])
            .agg(
                annual=("annual", "mean"),
                sharpe=("sharpe", "mean"),
                dd=("dd", "mean"),
                ex3=("ex3", "mean"),
                pass30=("passed", "sum"),
            )
            .reset_index()
            for d in data.values()
        ]
    ).to_csv(OUT / "seed_batches.csv", index=False)
    ref = reference()
    lock = dict(
        phase="DEVELOPMENT_LOCK",
        window=["2018-01-02", "2023-12-29"],
        physical_cutoff="2023-12-31",
        validation_window=["2024-01-01", "2026-07-24"],
        validation_opened=False,
        config_sha256=sha(OUT / "protocol.json"),
        reference=ref,
        accounts=len(data) * 90,
        phase1=len(main),
        phase2=len(follow),
        bases=summary,
        candidates=reviews,
        approved=winners,
        screen=pd.read_csv(OUT / "screen.csv").to_dict("records"),
        PRODUCTION_CONFIG_CHANGED=False,
        AUTO_PROMOTE=False,
        files={
            p.name: sha(p)
            for p in sorted(OUT.iterdir())
            if p.suffix in {".json", ".csv"}
            and p.name not in ["development_lock.json", "decision.json"]
            and not p.name.startswith("validation")
        },
    )
    seal(OUT / "development_lock.json", lock)
    print("Account count", lock["accounts"], "approved", winners)


if __name__ == "__main__":
    finalize(sys.argv[1])
