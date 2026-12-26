"""Run a development cohort. Weighted ranks and individual models are kept local."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import xgboost as xgb
from first_board_hermes.baseline import daily_relevance
from study51 import (
    OUT,
    V,
    D,
    PRIOR,
    LOCK,
    MODELS,
    KEYS,
    SEEDS,
    YEARS,
    check,
    read,
    sha,
    seal,
    base,
    design,
    ensemble,
)


def batches(panel, columns):
    for y in YEARS:
        train = panel[
            panel.trade_date.dt.year.between(y - 3, y - 1)
            & (panel.actual_exit_date < pd.Timestamp(y, 1, 1))
            & panel.label_exit_rule_net.notna()
        ]
        tr = train[
            train.groupby("trade_date").instrument_id.transform("size") >= 2
        ].reset_index(drop=True)
        te = panel[panel.trade_date.dt.year == y]
        check(
            tr.actual_exit_date.max() < pd.Timestamp(y, 1, 1) and len(te) > 0,
            "year barrier",
        )
        yield (
            y,
            (
                tr[columns],
                te[columns],
                daily_relevance(tr, target="label_exit_rule_net", n_bins=10).to_numpy(
                    "i"
                ),
                tr.trade_date.factorize(sort=True)[0],
                te.trade_date.to_numpy(),
            ),
        )


def fit(job):
    code, y, offset = job
    profile, cols = specs[code]
    tr, te, target, q, dates = folds[y]
    active = cols[:-1] if len(cols) == 4 and tr[cols[-1]].nunique() < 2 else cols
    X, Y = tr[active].to_numpy("f"), te[active].to_numpy("f")
    check(np.isfinite(X).any(axis=0).all(), "empty learned dimension")
    ranks = []
    for seed in SEEDS[offset : offset + 10]:
        model = xgb.XGBRanker(**(MODELS[profile] | {"random_state": seed}))
        model.fit(X, target, qid=q, verbose=False)
        ranks.append(pd.Series(model.predict(Y)).groupby(dates).rank(pct=True).values)
    ranks = np.array(ranks)
    check(np.isfinite(ranks).all(), code)
    path = V / code / f"{y}_{offset}.npy"
    np.save(path.with_suffix(".tmp.npy"), ranks)
    path.with_suffix(".tmp.npy").replace(path)
    return job


def combine(code):
    results = []
    for y in YEARS:
        z = np.concatenate(
            [np.load(V / code / f"{y}_{i}.npy") for i in range(0, 150, 10)]
        )
        blends = z.reshape(3, 50, -1).mean(axis=1)
        results.append(np.vstack([blends, ensemble(z[:10], folds[y][-1])]))
    rank = np.concatenate(results, axis=1)
    check(rank.shape == (4, 49946) and np.isfinite(rank).all(), "shape")
    if code in ("A_BASE_P1", "B_BASE_P2"):
        check(
            np.array_equal(rank[:3], np.load(D / ("BASE_" + code[0]) / "rank.npy")),
            "original rank",
        )
    np.save(V / code / "rank.npy", rank)
    return sha(V / code / "rank.npy")


def launch(stage, workers, replay_recent=False):
    global folds, specs
    check(not LOCK.exists(), "development closed")
    check(xgb.__version__ == read(PRIOR / "protocol.json")["xgb"], "xgboost")
    x = base()
    receipt = read(OUT / (stage + "_receipt.json"))
    path = V / (stage + ".parquet")
    check(sha(path) == receipt["sha256"], "factor delivery")
    z = pd.read_parquet(path)
    check(
        z[KEYS].equals(x[KEYS]) and list(z.columns[2:]) == receipt["fields"],
        "event alignment",
    )
    cols = receipt["fields"]
    x = x.join(z[cols])
    specs = design(x, stage, cols)
    print(stage, "design", list(specs), flush=True)
    if not specs:
        return
    use = sorted(set(t for _, c in specs.values() for t in c))
    folds = dict(batches(x, use))
    replay = {}
    if replay_recent:
        from cache51 import recent

        check(stage == "domestic", "recent scores only")
        for c in specs:
            (V / c).mkdir(exist_ok=True)
        replay = recent()
    jobs = []
    info = []
    for code, (profile, features) in specs.items():
        (V / code).mkdir(exist_ok=True)
        seal(
            V / code / "input.json",
            dict(
                features=features,
                profile=profile,
                protocol=sha(OUT / "protocol.json"),
                source=sha(OUT / (stage + "_receipt.json")),
            ),
        )
        for y in YEARS:
            tr, te, target, q, dates = folds[y]
            info.append(
                dict(
                    code=code,
                    year=y,
                    train=len(tr),
                    predict=len(te),
                    last_field_count=tr[features[-1]].count(),
                    backoff=len(features) == 4 and tr[features[-1]].nunique() < 2,
                )
            )
            if info[-1]["backoff"] or code in replay:
                # The three-column parent is identical by construction. Use its immutable seed ranks.
                continue
            jobs.extend(
                (code, y, i)
                for i in range(0, 150, 10)
                if not (V / code / f"{y}_{i}.npy").exists()
            )
    pd.DataFrame(info).to_csv(OUT / f"{stage}_training.csv", index=False)
    print("ten-seed batches", len(jobs), flush=True)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        for i, job in enumerate(pool.map(fit, jobs)):
            if i % 90 == 89:
                print(i + 1, job, flush=True)
    for r in info:
        if r["backoff"] and r["code"] not in replay:
            code = r["code"]
            y = r["year"]
            parent = code[0] + "_BASE_" + code[-2:]
            for i in range(0, 150, 10):
                src = V / parent / f"{y}_{i}.npy"
                dst = V / code / src.name
                if not dst.exists():
                    dst.hardlink_to(src)
                check(sha(dst) == sha(src), "parent replay")
    seal(
        OUT / f"{stage}_models.json",
        {
            code: (replay[code]["current"] if code in replay else combine(code))
            for code in specs
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["archive", "domestic", "alternative", "new"])
    p.add_argument("--workers", type=int, default=34)
    p.add_argument("--replay-recent", action="store_true")
    args = p.parse_args()
    launch(args.stage, args.workers, args.replay_recent)
