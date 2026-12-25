"""Run all tie schedules. Native account replay with an independent reference check."""

import sys
import pandas as pd
import numpy as np
from common import END, OUT, PORT, TIES, V, check, group_metric, read, seal, sha
import native as n
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed


def record(tag, group, j):
    rank = scores[tag][group]
    frame = n.pred(n.picks(rank, ties[j]), rank)
    result = n.run(frame)
    nav = n.audit(result)
    if j == 0:
        p = V / tag / ("b" + str(group))
        n.persist(p, result)
        frame.to_parquet(p / "picks.parquet", index=False)
        if tag in ("BASE_A", "BASE_B"):
            old = {"BASE_A": "P1_node80_F02_15_18", "BASE_B": "P2_node80_F02_15_20"}[tag]
            ref = PORT / "exhaust123_node_only_v1" / old / p.name / "nav.parquet"
            orig = pd.read_parquet(
                ref, columns=["trade_date", "total_asset"], filters=[("trade_date", "<", END)]
            )
            check(
                orig.trade_date.tolist() == n.days[:-1]
                and np.array_equal(orig.total_asset.to_numpy(), nav[:-1]),
                "historical daily NAV mismatch",
            )
    trades = result["trades"]
    return tag, group, j, nav, len(trades), len(result["rejections"])


def audit_native():
    original = n.fs._market_row
    n.init()
    q = n.fs._market_row
    frame = n.pred(n.picks(scores["BASE_A"][0], ties[0]), scores["BASE_A"][0])
    n.fs._market_row = original
    benchmark = n.ex.run_local_fixed_sleeve_backtest(
        frame,
        n.replace(
            n.market, market_lookup=n.market.bars.set_index(n.fs.KEYS, verify_integrity=True)
        ),
        config=n.cfg,
        start_date="2018-01-01",
        end_date=str(END.date()),
    )
    n.fs._market_row = q
    n.fast()
    replay = n.run(frame)
    for field in ["nav", "costs", "trades", "rejections"]:
        pd.testing.assert_frame_equal(benchmark[field], replay[field], check_exact=True)
    print("Native ledger matched", len(replay["trades"]), flush=True)


def run(stage, workers):
    global scores, ties
    cfg = (
        read(OUT / (stage + "_design.json"))
        if stage != "base"
        else ["BASE_A", "BASE_B", "BASE_AB_P1", "BASE_AB_P2"]
    )
    if not cfg:
        return
    scores = {k: np.load(V / k / "rank.npy") for k in cfg}
    ties = [np.random.default_rng(s).random(len(next(iter(scores.values()))[0])) for s in TIES]
    if stage == "base":
        audit_native()
    else:
        n.init()
        n.fast()
    calendar = pd.DatetimeIndex(n.days)
    pack = {k: [] for k in cfg}
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        futures = [
            pool.submit(record, k, b, j) for k in cfg for b in range(3) for j in range(30)
        ]
        for f in as_completed(futures):
            k, b, j, v, t, r = f.result()
            pack[k].append((b, j, v, t, r))
            if len(pack[k]) == 90:
                data = sorted(pack[k])
                nav = np.array([x[2] for x in data])
                np.savez_compressed(V / k / "assets.npz", v=nav)
                df = group_metric(nav, calendar)
                df.insert(0, "tie", [735100 + x[1] for x in data])
                df.insert(0, "batch", [x[0] for x in data])
                df.insert(0, "code", k)
                df["trades"] = [x[3] for x in data]
                df["rejections"] = [x[4] for x in data]
                df.to_csv(V / k / "metrics.csv", index=False)
                print(
                    k,
                    len(df),
                    round(df.annual.mean(), 5),
                    round(df.sharpe.mean(), 5),
                    round(df.dd.mean(), 5),
                    round(df.ex3.mean(), 5),
                    int(df.passed.sum()),
                    flush=True,
                )
    pd.concat([pd.read_csv(V / k / "metrics.csv") for k in cfg], ignore_index=True).to_csv(
        OUT / (stage + "_accounts.csv"), index=False
    )
    seal(
        OUT / (stage + "_execution.json"),
        dict(
            count=len(cfg) * 90,
            start=calendar[0],
            end=calendar[-1],
            days=len(calendar),
            executor_sha256=n.sha(n.ex.__file__),
            stock_sha256=n.sha(n.fs.__file__),
            fee=n.E,
            nav={k: sha(V / k / "assets.npz") for k in cfg},
            comparisons=(
                [
                    "Native full ledger vs optimized: exact",
                    "Two sets of three group ranks: exact",
                    "6 first-tie NAVs vs archived through penultimate day: exact",
                ]
                if stage == "base"
                else []
            ),
        ),
    )


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
