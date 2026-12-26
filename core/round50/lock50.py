"""Development-only adjudication. Call once after the external cohort is complete."""

import numpy as np
import pandas as pd
from common import YEARS, group_metric
from study50 import (
    OUT,
    V,
    D,
    PLAN,
    LOCK,
    LOCAL,
    CORE,
    BASES,
    MODELS,
    PRIOR,
    read,
    seal,
    sha,
    check,
    gates,
)
from book50 import scenario, jobs_for

PANELS = ["original", "three", "ten"]
METRICS = ["annual", "sharpe", "dd", "ex1", "ex2", "ex3"] + [str(y) for y in YEARS]
QUARTET = ["annual", "sharpe", "dd", "ex3"]


def cohort(stage, cols, dates, files):
    def include(name):
        files.append(stage + "_" + name)
        return OUT / files[-1]

    design = read(include("design.json"))
    expected = set()
    if stage == "local":
        expected.update(f"{base}_BASE_{p}" for base in BASES for p in MODELS)
    if cols:
        s = pd.read_csv(
            include("correlation.csv"), dtype={"left": str}, float_precision="round_trip"
        )
        check(set(s.left) == set(cols), "all pairs")
        for name in cols:
            part = s[s.left == name]
            check(set(part.right) == set(CORE) and len(part) == 4, "all four parents")
            if (part.mean_spearman.abs() < 0.40).all():
                expected.update(f"{base}_{name}_{p}" for base in BASES for p in MODELS)
    check(expected == set(design), "design completeness")
    if not expected:
        return []
    models = read(include("models.json"))
    ledger = read(include("execution.json"))
    train = pd.read_csv(include("training.csv"))
    check(len(train) == 6 * len(expected), "six years")
    df = pd.read_csv(
        include("accounts.csv"),
        float_precision="round_trip",
        keep_default_na=False,
        dtype={"factor": str},
    )
    check(
        set(df.code) == expected and len(df) == ledger["paths"] == len(design) * 181,
        "model completion",
    )
    for code in sorted(expected):
        folder = V / code
        check(
            sha(folder / "assets.npy") == ledger["nav"][code]
            and sha(folder / "rank.npy") == models[code],
            "ledger digest",
        )
        x = df.loc[df.code == code].reset_index(drop=True)
        check(
            list(zip(x.scenario, x.batch, x.tie))
            == [
                (scenario(g), g % 3, 735100 + i if g != 6 else -1) for _, g, i in jobs_for(code)
            ],
            "pairing",
        )
        nav = np.load(folder / "assets.npy")
        check(nav.shape == (181, 1457), "days")
        m = group_metric(nav, dates)
        check(
            np.allclose(m[METRICS], x[METRICS], rtol=0, atol=1e-12)
            and (m.passed == x.passed).all(),
            "asset audit",
        )
    return [df]


def summarise(df):
    rows = []
    for (code, style), group in df.groupby(["code", "scenario"], sort=False):
        check(len(group) == (1 if style == "ten" else 90), "incomplete family")
        rows.append(
            dict(
                code=code,
                base=code[0],
                profile=code[-2:],
                factor=code[2:-3],
                scenario=style,
                passed=int(group.passed.sum()),
                accounts=len(group),
                **group[METRICS + ["trades"]].mean().to_dict(),
            )
        )
    return pd.DataFrame(rows)


def compare(scores):
    lookup = scores.set_index(["code", "scenario"]).to_dict(orient="index")
    rows = []
    ordered = []
    for code in sorted({k[0] for k in lookup if k[0][2:-3] != "BASE"}):
        parent = code[0] + "_BASE_" + code[-2:]
        three = []
        for style in PANELS:
            c, p = lookup[code, style], lookup[parent, style]
            rule = gates(c, p)
            if style != "ten":
                rule["passed"] = c["passed"] > p["passed"]
            three.append(
                dict(
                    code=code,
                    parent=parent,
                    scenario=style,
                    passed=all(rule.values()),
                    failed=",".join(k for k, v in rule.items() if not v),
                    **{"delta_" + k: c[k] - p[k] for k in QUARTET + ["passed"]},
                )
            )
        passed = all(r["passed"] for r in three)
        if passed:
            ordered.append(
                tuple(-three[0]["delta_" + k] for k in ["ex3", "sharpe", "annual"]) + (code,)
            )
        rows.extend(dict(**r, all_passed=passed) for r in three)
    approved = [row[-1] for row in sorted(ordered)[:3]]
    return pd.DataFrame(rows), approved


def main():
    files = [
        "protocol.json",
        "external_receipt.json",
        "simple_daily_audit.json",
        "simple_micro_audit.json",
    ]
    receipt = read(OUT / "external_receipt.json")
    check(sha(D / "market.parquet") == read(PLAN)["inputs"]["market.parquet"], "calendar input")
    days = pd.read_parquet(D / "market.parquet", columns=["trade_date"]).trade_date.unique()
    dates = pd.DatetimeIndex(days).sort_values()
    check(len(dates) == 1457 and dates.max() == pd.Timestamp("2023-12-29"), "date lock")
    scans = cohort("local", LOCAL, dates, files) + cohort(
        "external", list(receipt["hashes"]), dates, files
    )
    df = pd.concat(scans, ignore_index=True)
    scores = summarise(df)
    comp, approved = compare(scores)
    for name, t in [("summary.csv", scores), ("comparisons.csv", comp)]:
        t.to_csv(OUT / name, index=False)
        files.append(name)
    seal(
        LOCK,
        dict(
            approved=approved,
            development_end="2023-12-29",
            artifacts={f: sha(OUT / f) for f in files},
            development_accounts=len(df),
            reference=read(PRIOR / "development_lock.json")["reference"],
            records=comp.to_dict(orient="records"),
            disposition="APPROVED_ONCE" if approved else "STOPPED_AT_DEV",
            AUTO_PROMOTE=False,
            PRODUCTION_CONFIG_CHANGED=False,
        ),
    )
    print(len(df), "approved:", approved)


if __name__ == "__main__":
    main()
