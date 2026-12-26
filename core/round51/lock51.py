"""Development-only adjudication. Call once after the external cohort is complete."""

import numpy as np
import pandas as pd
from common import YEARS, group_metric
from study51 import (
    OUT,
    V,
    D,
    PLAN,
    LOCK,
    DAILY,
    RECENT,
    WIDE,
    EARLY,
    ALT,
    END,
    FIRST,
    CORE,
    BASES,
    MODELS,
    read,
    seal,
    sha,
    check,
    gates,
)
from book51 import scenario, jobs_for

PANELS = ["original", "ten"]
METRICS = ["annual", "sharpe", "dd", "ex1", "ex2", "ex3"] + [str(y) for y in YEARS]
QUARTET = ["annual", "sharpe", "dd", "ex3"]


EXTRAS = ["costs", "flow", "context"]


def cohort(stage, cols, dates, files, skipped):
    def include(name):
        files.append(stage + "_" + name)
        return OUT / files[-1]

    design = read(include("design.json"))
    expected = set()
    if stage == "archive":
        expected.update(f"{base}_BASE_{p}" for base in BASES for p in MODELS)
    if cols:
        s = pd.read_csv(
            include("correlation.csv"),
            dtype={"left": str},
            float_precision="round_trip",
        )
        check(set(s.left) == set(cols), "all pairs")
        check(len(s) == len(cols) * 6, "correlation matrix")
        for name in cols:
            for bid, core in BASES.items():
                part = s[(s.left == name) & (s.base == bid)]
                check(set(part.right) == set(core) and len(part) == 3, "matched parent")
                ok = (part.mean_spearman.abs() < 0.45).all()
                check(part.eligible.eq(ok).all(), "threshold")
                if ok:
                    expected.update(f"{bid}_{name}_{p}" for p in MODELS)
    if stage in EXTRAS:
        prereg = read(include("registered.json"))
        check(
            set(prereg["candidates"]) == expected
            and prereg["protocol"] == sha(PLAN)
            and prereg["source"] == sha(OUT / (stage + "_receipt.json")),
            "additional candidates",
        )
        folds = pd.read_csv(include("all_folds.csv"))
        check(
            len(folds) == 6 * len(expected) and set(folds.code) == expected,
            "training days",
        )
        early = pd.read_csv(include("ten.csv"), float_precision="round_trip")
        check(
            set(early.code) == expected and len(early) == len(expected),
            "ten-seed coverage",
        )
        parents = pd.read_csv(
            OUT / "archive_accounts.csv", float_precision="round_trip"
        )
        parents = (
            parents[(parents.factor == "BASE") & (parents.scenario == "ten")]
            .set_index("code")
            .to_dict("index")
        )
        for t in early.to_dict("records"):
            par = parents[t["parent"]]
            check(
                t["parent"] == t["code"][0] + "_BASE_" + t["code"][-2:],
                "parent identity",
            )
            decision = all(gates(t, par).values()) and t["passed"] >= par["passed"]
            check(decision == t["advance"], "ordered veto")
            if not decision:
                skipped.append(dict(stage=stage, status="STOPPED_AT_TEN", **t))
        expected = set(early.loc[early.advance, "code"])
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
        set(df.code) == expected and len(df) == ledger["paths"] == len(design) * 91,
        "model completion",
    )
    if stage in EXTRAS:
        left = early[early.advance].set_index("code").sort_index()
        right = df[df.scenario == "ten"].set_index("code").sort_index()
        check(
            left.index.equals(right.index)
            and np.array_equal(left[METRICS].values, right[METRICS].values),
            "ten recomputation",
        )
    replay = pd.read_csv(include("replay.csv"))
    check(
        set(replay.code) == expected
        and replay.identical.all()
        and len(replay) == len(expected),
        "independent execution",
    )
    event_years = pd.read_parquet(
        D / "base.parquet",
        columns=["trade_date"],
        filters=[("trade_date", ">=", FIRST)],
    ).trade_date.dt.year.to_numpy()
    for code in sorted(expected):
        check(
            design[code]
            == [
                code[-2:],
                BASES[code[0]] + ([] if code[2:-3] == "BASE" else [code[2:-3]]),
            ],
            "features",
        )
        mfolds = train[train.code == code]
        check(sorted(mfolds.year) == YEARS, "fold membership")
        for year in mfolds.loc[mfolds.backoff, "year"]:
            ix = event_years == year
            parent = code[0] + "_BASE_" + code[-2:]
            check(
                np.array_equal(
                    np.load(V / code / "rank.npy")[:, ix],
                    np.load(V / parent / "rank.npy")[:, ix],
                ),
                "cold-start value",
            )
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
                (scenario(g), g % 3, 735100 + i if g != 3 else -1)
                for _, g, i in jobs_for(code)
            ],
            "pairing",
        )
        nav = np.load(folder / "assets.npy")
        check(nav.shape == (91, 1457), "days")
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


def compare(scores, verified):
    lookup = scores.set_index(["code", "scenario"]).to_dict(orient="index")
    rows = []
    paired = []
    for code in sorted({key[0] for key in lookup if key[0][2:-3] != "BASE"}):
        parent = code[0] + "_BASE_" + code[-2:]
        pair = []
        for style in PANELS:
            c, p = lookup[code, style], lookup[parent, style]
            rule = gates(c, p)
            rule["passed"] = c["passed"] >= p["passed"]
            pair.append(
                dict(
                    code=code,
                    parent=parent,
                    scenario=style,
                    metric_pass=all(rule.values()),
                    failed=",".join(k for k, v in rule.items() if not v),
                    **{"delta_" + k: c[k] - p[k] for k in QUARTET + ["passed"]},
                )
            )
        clock = verified[code[2:-3]]
        passed = clock and all(r["metric_pass"] for r in pair)
        rows.extend(dict(**r, clock=clock, eligible=passed) for r in pair)
        paired.append(
            dict(
                code=code,
                parent=parent,
                clock=clock,
                eligible=passed,
                **{r["scenario"] + "_pass": r["metric_pass"] for r in pair},
                **{
                    "min_delta_" + k: min(r["delta_" + k] for r in pair)
                    for k in ["ex3", "sharpe", "annual", "dd", "passed"]
                },
            )
        )
    rank = pd.DataFrame(paired).sort_values(
        ["eligible", "min_delta_ex3", "min_delta_sharpe", "min_delta_annual", "code"],
        ascending=[False, False, False, False, True],
        ignore_index=True,
    )
    rank.insert(0, "rank", rank.index + 1)
    rank["approved"] = rank.eligible & (rank["rank"] <= 3)
    rank["status"] = np.select(
        [rank.approved, rank.eligible, ~rank.clock],
        ["APPROVED_ONCE", "BELOW_TOP_THREE", "TIMING_DIAGNOSTIC"],
        "STOPPED_AT_DEV",
    )
    return pd.DataFrame(rows), rank


def main():
    check(not LOCK.exists(), "already adjudicated")
    files = ["protocol.json", "alt51_audit.json", "new_manifest_audit.json"]
    if (OUT / "identical_fold_replay.json").is_file():
        files.append("identical_fold_replay.json")
        ranks = read(OUT / "domestic_models.json")
        prior = read(OUT.parent / "round50/local_models.json")
        receipt = read(OUT / files[-1])
        check(
            set(receipt) == {k for k in ranks if k[2:-3] in RECENT},
            "expected score replays",
        )
        for k, record in receipt.items():
            check(
                record["prior"] == prior[k] and record["current"] == ranks[k],
                "prior scores",
            )
    cfg = read(PLAN)
    check(
        sha(D / "market.parquet") == cfg["raw_development"]["market.parquet"],
        "calendar input",
    )
    dates = pd.DatetimeIndex(
        pd.read_parquet(
            D / "market.parquet", columns=["trade_date"]
        ).trade_date.unique()
    ).sort_values()
    check(
        len(dates) == 1457 and dates.min() == FIRST and dates.max() == END, "calendar"
    )
    verified = {}
    scans = []
    unavailable = []
    skipped = []
    files.append("flow_audit.json")
    for stage, required in [
        ("archive", WIDE + EARLY),
        ("domestic", DAILY + RECENT),
        ("alternative", ALT),
        ("new", None),
        *[(k, None) for k in EXTRAS],
    ]:
        files.append(stage + "_receipt.json")
        receipt = read(OUT / files[-1])
        names = receipt["fields"]
        if stage == "new":
            check(
                names == read(OUT / "new_manifest_audit.json")["received"],
                "new identifiers",
            )
        check(sha(V / (stage + ".parquet")) == receipt["sha256"], "materialized values")
        check(
            len(set(names)) == len(names)
            and not set(names) & (set(verified) | set(CORE)),
            "duplicate field",
        )
        if stage == "alternative":
            unavailable = receipt.get("unavailable", [])
            check(set(unavailable).isdisjoint(names), "availability")
            check(
                all(isinstance(receipt["verified"][k], bool) for k in names),
                "clock evidence",
            )
            audit = read(OUT / "alt51_audit.json")
            check(
                all(audit["verified"][k] is receipt["verified"][k] for k in names),
                "clock mismatch",
            )
            verified.update({k: receipt["verified"][k] for k in names})
        else:
            verified.update({k: True for k in names})
        if required is not None:
            check(
                set(names + receipt.get("unavailable", [])) == set(required),
                "research universe",
            )
        scans += cohort(stage, names, dates, files, skipped)
    files.append("screened_out.csv")
    pd.DataFrame(skipped).to_csv(OUT / files[-1], index=False)
    df = pd.concat(scans, ignore_index=True)
    scores = summarise(df)
    comp, ranking = compare(scores, verified)
    approved = ranking.loc[ranking.approved, "code"].tolist()
    for name, t in [
        ("summary.csv", scores),
        ("comparisons.csv", comp),
        ("ranking.csv", ranking),
    ]:
        t.to_csv(OUT / name, index=False)
        files.append(name)
    seal(
        LOCK,
        dict(
            approved=approved,
            development_end=str(END.date()),
            unavailable=unavailable,
            validation=cfg["validation"],
            artifacts={f: sha(OUT / f) for f in files},
            development_accounts=len(df),
            stopped_at_ten=skipped,
            screen_only_paths=len(skipped),
            ranking=ranking.to_dict(orient="records"),
            matched_deltas=comp.to_dict(orient="records"),
            summary=scores.to_dict(orient="records"),
            disposition="APPROVED_ONCE" if approved else "STOPPED_AT_DEV",
            AUTO_PROMOTE=False,
            PRODUCTION_CONFIG_CHANGED=False,
        ),
    )
    print(len(df), "approved", approved)


if __name__ == "__main__":
    main()
