"""Sequential development-only extensions. One ten-seed veto before costly 90-path replay."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import fit51 as f
from study51 import (
    OUT,
    V,
    D,
    LOCK,
    KEYS,
    YEARS,
    FIRST,
    END,
    PLAN,
    MODELS,
    BASES,
    CORE,
    read,
    check,
    seal,
    sha,
    base,
    gates,
    ensemble,
)
from screen import daily
from common import group_metric


def evaluate10(code):
    import native as n

    y = []
    for year in YEARS:
        z = np.load(V / code / f"{year}_0.npy")
        y.append(ensemble(z, f.folds[year][-1]))
    rank = np.concatenate(y)
    check(len(rank) == 49946, "clock")
    frame = n.pred(n.picks(rank, n.ids), rank)
    nav = n.run(frame)
    val = n.audit(nav)
    m = group_metric(val.reshape(1, -1), n.days).iloc[0].to_dict()
    m["passed"] = int(m["passed"])
    parent = code[0] + "_BASE_" + code[-2:]
    p = parents[parent]
    ok = gates(m, p) | {"accounts": m["passed"] >= p["passed"]}
    return dict(
        code=code,
        parent=parent,
        advance=all(ok.values()),
        failed=",".join(k for k in ok if not ok[k]),
        **m,
    )


def jobs(calls, workers):
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        for i, k in enumerate(pool.map(f.fit, calls)):
            if i % 60 == 59:
                print(i + 1, k, flush=True)


def run(stage, workers):
    global parents
    check(not LOCK.exists(), "development closed")
    data = base()
    receipt = read(OUT / (stage + "_receipt.json"))
    check(sha(V / (stage + ".parquet")) == receipt["sha256"], "values")
    raw = pd.read_parquet(V / (stage + ".parquet"))
    check(
        raw[KEYS].equals(data[KEYS]) and raw.columns[2:].tolist() == receipt["fields"],
        "exact coverage",
    )
    check(
        not (
            set(receipt["fields"])
            & set(CORE + read(PLAN)["pool1"] + read(PLAN)["pool2"])
        ),
        "name collision",
    )
    data = data.join(raw[receipt["fields"]])
    dev = data[data.trade_date.between(FIRST, END)]
    specs = {}
    corrs = []
    for k, cols in BASES.items():
        for name in receipt["fields"]:
            part = [daily(dev, name, c) for c in cols]
            ok = all(abs(r["mean_spearman"]) < 0.45 for r in part)
            corrs.extend(
                dict(**r, base=k, covered=int(dev[name].count()), eligible=ok)
                for r in part
            )
            if ok:
                for p in MODELS:
                    specs[f"{k}_{name}_{p}"] = (p, cols + [name])
    seal(
        OUT / (stage + "_registered.json"),
        dict(
            candidates=specs,
            source=sha(OUT / (stage + "_receipt.json")),
            protocol=sha(PLAN),
            phase="supplemental, after primary development, before holdout",
            rule="Same parent and gate. Eliminate if the deterministic ten fails. Only survivors run 90 accounts. Count every trial. One pooled holdout list, at most three.",
        ),
    )
    pd.DataFrame(corrs).to_csv(OUT / (stage + "_correlation.csv"), index=False)
    f.specs = specs
    f.folds = dict(f.batches(data, CORE + receipt["fields"]))
    plan = []
    for code, (p, features) in specs.items():
        (V / code).mkdir(exist_ok=True)
        seal(
            V / code / "input.json",
            dict(
                profile=p,
                features=features,
                protocol=sha(PLAN),
                source=sha(OUT / (stage + "_receipt.json")),
            ),
        )
        for y, (tr, te, *_) in f.folds.items():
            backoff = tr[features[-1]].nunique() < 2
            plan.append(
                dict(
                    code=code,
                    year=y,
                    train=len(tr),
                    predict=len(te),
                    last_field_count=tr[features[-1]].count(),
                    backoff=backoff,
                )
            )
            if backoff:
                for d in range(0, 150, 10):
                    a = V / (code[0] + "_BASE_" + p) / f"{y}_{d}.npy"
                    dest = V / code / a.name
                    if not dest.exists():
                        dest.hardlink_to(a)
                    check(sha(a) == sha(dest), "no-training match")
    train = pd.DataFrame(plan)
    train.to_csv(OUT / (stage + "_all_folds.csv"), index=False)
    print(stage, len(specs), "ten-seed development tests", flush=True)
    jobs(
        [
            (c, y, 0)
            for c in specs
            for y in YEARS
            if not (V / c / f"{y}_0.npy").exists()
        ],
        workers,
    )
    import native as n

    n.V = D
    n.init()
    parent = pd.read_csv(OUT / "archive_accounts.csv", float_precision="round_trip")
    parents = (
        parent[(parent.factor == "BASE") & (parent.scenario == "ten")]
        .set_index("code")
        .to_dict("index")
    )
    with ProcessPoolExecutor(
        min(workers, 20), mp_context=mp.get_context("fork")
    ) as pool:
        df = pd.DataFrame(pool.map(evaluate10, specs))
    df.to_csv(OUT / (stage + "_ten.csv"), index=False)
    kept = {k: specs[k] for k in df.loc[df.advance, "code"]}
    seal(OUT / (stage + "_design.json"), kept)
    print("ten survivors", list(kept), flush=True)
    if not kept:
        return
    train[train.code.isin(kept)].to_csv(OUT / (stage + "_training.csv"), index=False)
    jobs(
        [
            (c, y, d)
            for c in kept
            for y in YEARS
            for d in range(10, 150, 10)
            if not (V / c / f"{y}_{d}.npy").exists()
        ],
        workers,
    )
    seal(OUT / (stage + "_models.json"), {code: f.combine(code) for code in kept})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage")
    p.add_argument("--workers", type=int, default=34)
    args = p.parse_args()
    run(args.stage, args.workers)
