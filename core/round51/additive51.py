"""New research ledger. Add one continuous daily rank to the frozen A/P1 predictions.
No further access to the post-2025 period. No alternate signs or optimized weights.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import pandas as pd
from common import group_metric
from study51 import (
    KEYS,
    FIRST,
    END,
    OUT,
    V,
    D,
    TIES,
    read,
    seal,
    check,
    sha,
    base,
    gates,
)
from screen import daily
from book51 import jobs_for, scenario

P = OUT / "additive"
Q = V / "additive"
CONTROL = "A_BASE_P1"
PAST = {
    "costs": {
        "closing_cross_share": -1,
        "opening_burst": 1,
        "price_cost_spread": -1,
        "peak_flow_discount": 1,
        "downhill_liquidity": -1,
    },
    "flow": {
        "liq_burst_bias": 1,
        "liq_down_absorb": 1,
        "liq_close_pressure": 1,
        "flow_opposed_p5": 1,
        "flow_absorb_p10": 1,
        "flow_block_surprise_t": 1,
    },
    "context": {
        "peer_corr60": 1,
        "peer_breadth": 1,
        "leader_runup": 1,
        "leader_liquidity": -1,
        "leader_open": 1,
        "leader_surprise": 1,
        "relative_strength": 1,
        "peer_overnight": -1,
    },
}


def blend(ranks, values, days, sign):
    check(sign in (-1, 1) and ranks.shape == (4, len(values)), "single oriented rank")
    s = pd.Series(values, dtype=float)
    group = s.groupby(np.asarray(days))
    size = group.transform("size")
    centered = (group.rank() - (group.transform("count") + 1) / 2) / group.transform(
        "count"
    )
    addition = sign * centered.fillna(0).to_numpy() / (50 * np.sqrt(size.to_numpy()))
    return ranks + addition


def account(job):
    import native as n

    code, g, i = job
    values = scores[code][g]
    ix = n.picks(values, n.ids if g == 3 else ties[i])
    raw = n.run(n.pred(ix, values))
    assets = n.audit(raw)
    if i == 0:
        folder = Q / window / code / str(g)
        folder.parent.mkdir(exist_ok=True, parents=True)
        n.persist(folder, raw)
        n.pred(ix, values).to_parquet(folder / "picks.parquet", index=False)
    return dict(
        code=code,
        scenario=scenario(g),
        batch=g % 3,
        tie=-1 if g == 3 else TIES[i],
        trades=len(raw["trades"]),
    ), assets


def run_accounts(jobs, workers):
    import native as n

    if not jobs:
        return pd.DataFrame()
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        records = list(pool.map(account, jobs, chunksize=2))
    data = pd.DataFrame(r[0] for r in records)
    assets = np.stack([r[1] for r in records])
    for key, ids in data.groupby(["code", "scenario"]).indices.items():
        path = Q / window / key[0]
        path.mkdir(exist_ok=True, parents=True)
        np.save(path / (key[1] + ".npy"), assets[ids])
    return pd.concat([data, group_metric(assets, pd.DatetimeIndex(n.days))], axis=1)


def mean(x):
    out = x.mean(numeric_only=True).to_dict()
    out.update(passed=int(x.passed.sum()), paths=len(x))
    return out


def assess(frame, controls):
    rows = []
    for (code, mode), block in frame.groupby(["code", "scenario"]):
        parent = controls[controls.scenario == mode]
        check(
            len(parent) == len(block) and len(block) == (1 if mode == "ten" else 90),
            "paired",
        )
        a, b = mean(block), mean(parent)
        decisions = gates(a, b) | {"count": a["passed"] >= b["passed"]}
        rows.append(
            dict(
                code=code,
                scenario=mode,
                passed_gate=all(decisions.values()),
                failed=",".join(k for k in decisions if not decisions[k]),
                **a,
                **{
                    "delta_" + k: a[k] - b[k]
                    for k in ["annual", "sharpe", "dd", "ex3", "passed"]
                },
            )
        )
    return pd.DataFrame(rows)


def develop(batch, sources, workers):
    global scores, ties, window
    window = "development"
    P.mkdir(exist_ok=True)
    Q.mkdir(exist_ok=True)
    check(not (P / "lock.json").exists(), "continuation sealed")
    x = base()
    x = x[x.trade_date >= FIRST].reset_index(drop=True)
    ref = np.load(V / CONTROL / "rank.npy")
    check(
        sha(V / CONTROL / "rank.npy") == read(OUT / "archive_models.json")[CONTROL],
        "anchor",
    )
    seal(
        P / f"{batch}_policy.json",
        dict(
            features=sources,
            cutoff="2023-12-29",
            parent=CONTROL,
            definition="Add centered within-day midrank divided by 50 times the square root of universe size. Missing is neutral. One factor per test, no extra execution filters.",
            gate=read(OUT / "protocol.json")["screening"],
            order=read(OUT / "protocol.json")["selection"],
            history="Top 3 at most under one separate lock. Descriptive 2018-2025 comparison only. 2026 excluded.",
        ),
    )
    scores = {}
    corr = []
    for name, fields in sources.items():
        data = V / (name + ".parquet")
        check(
            sha(data) == read(OUT / (name + "_receipt.json"))["sha256"],
            "projection identity",
        )
        z = pd.read_parquet(
            data,
            columns=KEYS + list(fields),
            filters=[("trade_date", ">=", FIRST), ("trade_date", "<", END)],
        )
        check(z[KEYS].equals(x[KEYS]), "dates")
        z = z.join(x[["F02", "F15", "F18"]])
        for k, direction in fields.items():
            rows = [daily(z, k, v) for v in ["F02", "F15", "F18"]]
            ok = all(abs(r["mean_spearman"]) < 0.45 for r in rows)
            corr.extend(dict(**r, eligible=ok) for r in rows)
            if ok:
                scores[k] = blend(ref, z[k], z.trade_date, direction)
    pd.DataFrame(corr).to_csv(P / f"{batch}_correlation.csv", index=False)
    import native as n

    n.V = D
    n.init()
    n.fast()
    ties = [n.tie(seed) for seed in TIES]
    parent = pd.read_csv(V / CONTROL / "paths.csv", float_precision="round_trip")
    ten = run_accounts([(c, 3, 0) for c in scores], min(workers, len(scores)))
    m = assess(ten, parent)
    selected = m.loc[m.passed_gate, "code"].tolist()
    print(batch, len(scores), "ten pass", selected, flush=True)
    m.to_csv(P / f"{batch}_ten.csv", index=False)
    main = run_accounts([j for c in selected for j in jobs_for(c) if j[1] < 3], workers)
    all_paths = pd.concat([ten, main], ignore_index=True)
    all_paths.to_csv(P / f"{batch}_paths.csv", index=False)
    a = assess(all_paths, parent)
    a.to_csv(P / f"{batch}_summary.csv", index=False)
    print(
        a[a.scenario == "original"][
            [
                "code",
                "delta_annual",
                "delta_sharpe",
                "delta_dd",
                "delta_ex3",
                "delta_passed",
                "passed_gate",
            ]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    develop("original", PAST, args.workers)
