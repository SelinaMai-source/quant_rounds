"""Deterministic rolling NDCG model batches with saved seed-level completion boundaries."""

import sys
import hashlib
import pandas as pd
import numpy as np
from common import (
    BASES,
    BOTH,
    END,
    FIRST,
    KEYS,
    OUT,
    PARAM,
    PORT,
    SEEDS,
    V,
    YEARS,
    check,
    parquet,
    read,
    seal,
    sha,
)
import xgboost as xgb
from first_board_hermes.baseline import daily_relevance
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import time


def inputs(stage):
    x = parquet(V / ("base.parquet" if stage == "base" else "expanded.parquet"))
    check(
        x.trade_date.max() < END and x.actual_exit_date.dropna().max().year <= 2022,
        "training cutoff",
    )
    return x


def design(stage):
    if stage == "base":
        return {
            **{"BASE_" + k: dict(base=k, features=cols) for k, cols in BASES.items()},
            **{"BASE_AB_" + PARAM[k]: dict(base=k, features=BOTH) for k in BASES},
        }
    return read(OUT / (stage + "_design.json"))


def folds(x, cols):
    jobs = {}
    log = []
    for y in YEARS:
        part = x[
            x.trade_date.dt.year.between(y - 3, y - 1)
            & (x.actual_exit_date < pd.Timestamp(y, 1, 1))
            & x.label_exit_rule_net.notna()
        ]
        tr = part[part.groupby("trade_date").instrument_id.transform("size") >= 2].reset_index(
            drop=True
        )
        te = x[x.trade_date.dt.year == y]
        check(tr.actual_exit_date.max() < pd.Timestamp(y, 1, 1) and len(te) > 0, "maturity")
        relevance = daily_relevance(tr, target="label_exit_rule_net", n_bins=10).to_numpy("i")
        jobs[y] = (
            tr[cols].to_numpy("f"),
            te[cols].to_numpy("f"),
            relevance,
            tr.trade_date.factorize(sort=True)[0],
            te.trade_date.to_numpy(),
        )
        log.append(
            dict(year=y, train=len(tr), test=len(te), latest_exit=tr.actual_exit_date.max())
        )
    seal(OUT / "folds.json", log)
    return jobs


def run_batch(job):
    tag, y, offset = job
    cfg = configs[tag]
    ix = [columns.index(x) for x in cfg["features"]]
    tr, te, relevance, q, dates = data[y]
    X, Y = tr[:, ix], te[:, ix]
    check(np.isfinite(X).any(axis=0).all(), "empty training input " + tag)
    ranks = []
    for seed in SEEDS[offset : offset + 10]:
        params = protocol["models"][PARAM[cfg["base"]]] | {"random_state": seed}
        check(
            params["subsample"] == params["colsample_bytree"] == 1
            and params["colsample_bynode"] == 0.8,
            "model",
        )
        v = xgb.XGBRanker(**params).fit(X, relevance, qid=q, verbose=False).predict(Y)
        check(np.isfinite(v).all(), "invalid prediction")
        ranks.append(pd.Series(v).groupby(dates).rank(pct=True).values)
    path = V / tag / f"{y}_{offset}.npy"
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, ranks)
    tmp.replace(path)
    return tag, y, offset


def train(stage, workers):
    global data, configs, protocol, columns
    configs = design(stage)
    if not configs:
        return
    x = inputs(stage)
    protocol = read(OUT / "protocol.json")
    check(protocol["xgb"] == xgb.__version__, "xgb mismatch")
    columns = sorted(set(t for c in configs.values() for t in c["features"]))
    data = folds(x, columns)
    jobs = []
    for k, c in configs.items():
        folder = V / k
        folder.mkdir(exist_ok=True)
        seal(
            folder / "config.json",
            dict(
                c,
                protocol=sha(OUT / "protocol.json"),
                input=hashlib.sha256(
                    pd.util.hash_pandas_object(
                        x[KEYS + c["features"] + ["actual_exit_date", "label_exit_rule_net"]],
                        index=False,
                    ).values.tobytes()
                ).hexdigest(),
            ),
        )
        jobs.extend(
            (k, y, i)
            for y in YEARS
            for i in range(0, 150, 10)
            if not (folder / f"{y}_{i}.npy").exists()
        )
    start = time.monotonic()
    print(stage, len(jobs), "ten-seed tasks", flush=True)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        futures = [pool.submit(run_batch, j) for j in jobs]
        for n, f in enumerate(as_completed(futures), 1):
            ans = f.result()
            if n % 25 == 0 or n == len(jobs):
                print(n, len(jobs), ans, round(time.monotonic() - start, 2), flush=True)
    for k in configs:
        groups = []
        for y in YEARS:
            z = np.concatenate([np.load(V / k / f"{y}_{i}.npy") for i in range(0, 150, 10)])
            check(z.shape == (150, len(data[y][-1])), "seed rows")
            groups.append(z.reshape(3, 50, -1).mean(axis=1))
        pred = np.concatenate(groups, axis=1)
        check(pred.shape == (3, len(x[x.trade_date >= FIRST])), "prediction alignment")
        np.save(V / k / "rank.npy", pred)
        if k in ("BASE_A", "BASE_B"):
            old = (
                PORT
                / "exhaust123_node_only_v1"
                / ({"BASE_A": "P1_node80_F02_15_18", "BASE_B": "P2_node80_F02_15_20"}[k])
            )
            prefix = np.load(old / "rank.npy", mmap_mode="r")[:, : pred.shape[1]]
            check(np.array_equal(prefix, pred), "historical development scores changed: " + k)
            print(k, "exact development rank match", pred.shape, flush=True)


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))
