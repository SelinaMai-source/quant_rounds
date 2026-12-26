"""Native paired accounts for each seed interpretation. Historical files are read only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import pandas as pd
from common import group_metric, TIES, FIRST, KEYS
from study51 import OUT, V, D, PLAN, LOCK, check, read, seal, sha, base


def scenario(i):
    return ["original", "ten"][i // 3]


def jobs_for(code):
    return [(code, g, i) for g in range(4) for i in range(1 if g == 3 else 30)]


def run(job):
    code, g, i = job
    import native as n

    s = scores[code][g]
    k = n.picks(s, n.ids if g == 3 else ties[i])
    frame = n.pred(k, s)
    result = n.run(frame)
    v = n.audit(result)
    if i == 0:
        folder = V / code / f"b{g}"
        n.persist(folder, result)
        frame.to_parquet(folder / "picks.parquet", index=False)
    return code, g, i, v, len(result["trades"]), len(result["rejections"])


def compare_to_archive(code, v):
    folder = D / ("BASE_" + code[0])
    original = np.load(folder / "assets.npz")["v"]
    check(np.array_equal(v[:90], original), "original 90 accounts changed")


def collapse(code, records):
    group = sorted(records)
    check(
        [(g, i) for g, i, *_ in group] == [(g, i) for _, g, i in jobs_for(code)],
        "missing paired paths",
    )
    nav = np.stack([r[2] for r in group])
    if code in ("A_BASE_P1", "B_BASE_P2"):
        compare_to_archive(code, nav)
    np.save(V / code / "assets.npy", nav)
    met = group_metric(nav, calendar)
    met = met.assign(
        code=code,
        base=code[0],
        profile=code[-2:],
        factor=code[2:-3],
        scenario=[scenario(g) for g, *_ in group],
        batch=[g % 3 for g, *_ in group],
        tie=[TIES[i] if g != 3 else -1 for g, i, *_ in group],
        trades=[r[3] for r in group],
        rejections=[r[4] for r in group],
    )
    met.to_csv(V / code / "paths.csv", index=False)
    return met


def launch(stage, workers):
    global scores, ties, calendar
    check(not LOCK.exists(), "development sealed")
    specs = read(OUT / f"{stage}_design.json")
    if not specs:
        return
    ranking = read(OUT / f"{stage}_models.json")
    x = base()
    check(
        sha(D / "market.parquet") == read(PLAN)["raw_development"]["market.parquet"],
        "market identity",
    )
    import native as n

    n.V = D
    n.init()
    check(
        n.P.rename(columns={"signal_date": "trade_date"}).equals(
            x.loc[x.trade_date >= FIRST, KEYS].reset_index(drop=True)
        ),
        "event order",
    )
    n.fast()
    scores = {}
    for code in specs:
        path = V / code / "rank.npy"
        check(sha(path) == ranking[code], code)
        scores[code] = np.load(path)
    calendar = pd.DatetimeIndex(n.days)
    ties = [n.tie(s) for s in TIES]
    tasks = [j for k in scores for j in jobs_for(k)]
    results = {k: [] for k in scores}
    rows = []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        for code, g, i, v, closed, rejected in pool.map(run, tasks, chunksize=2):
            results[code].append((g, i, v, closed, rejected))
            if len(results[code]) == 91:
                rows.append(collapse(code, results.pop(code)))
                print(code, "complete", flush=True)
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(OUT / f"{stage}_accounts.csv", index=False)
    seal(
        OUT / f"{stage}_execution.json",
        dict(
            paths=len(df),
            days=len(calendar),
            nav={k: sha(V / k / "assets.npy") for k in specs},
            executor=n.sha(n.ex.__file__),
            engine=n.sha(n.fs.__file__),
            cost=n.E,
            config=n.asdict(n.cfg),
        ),
    )
    print(len(df), "native paths", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage",
        choices=(
            "archive",
            "domestic",
            "alternative",
            "new",
            "costs",
            "flow",
            "context",
            "pressure",
            "participation",
        ),
    )
    p.add_argument("--workers", type=int, default=30)
    args = p.parse_args()
    launch(args.stage, args.workers)
