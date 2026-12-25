"""Paired top-three turnover and joint improvement, without fitting any new models."""

from common import OUT, V, FIRST, KEYS, TIES, parquet, read, check
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor


def overlap(tag):
    base = parents[tag]
    x = np.load(V / tag / "rank.npy")
    y = np.load(V / base / "rank.npy")
    samples = []
    for batch in range(3):
        for i, tie in enumerate(TIES):

            def select(score):
                ordered = np.lexsort((shuffles[i], -score, days))
                return ordered[positions]

            a = select(x[batch])
            b = select(y[batch])
            same = (a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1)
            samples.append(
                dict(
                    code=tag,
                    batch=batch,
                    tie=tie,
                    retained=same.mean() / 3,
                    any_change=(same < 3).mean(),
                    none_retained=(same == 0).mean(),
                )
            )
    return pd.DataFrame(samples)


def main():
    global days, positions, shuffles, parents
    lock = read(OUT / "development_lock.json")
    parents = {r["code"]: r["parent"] for r in lock["candidates"]}
    parents.update(BASE_AB_P1="BASE_A", BASE_AB_P2="BASE_B")
    events = parquet(V / "base.parquet", KEYS, FIRST)
    days = events.trade_date.factorize(sort=True)[0]
    starts = np.r_[0, np.where(np.diff(days))[0] + 1]
    positions = starts[:-1, None] + np.arange(3)
    check(len(positions) == 1455, "eligible signal days")
    shuffles = [np.random.default_rng(t).random(len(days)) for t in TIES]
    files = [
        OUT / (k + "_accounts.csv")
        for k in ["base", "stage1", "stage2"]
        if (OUT / (k + "_accounts.csv")).exists()
    ]
    metrics = (
        pd.concat([pd.read_csv(p, float_precision="round_trip") for p in files])
        .set_index(["code", "batch", "tie"])
        .sort_index()
    )
    with ProcessPoolExecutor(8) as pool:
        changes = pd.concat(pool.map(overlap, parents))
    rows = []
    for tag, base in parents.items():
        raw = metrics.loc[tag]
        ref = metrics.loc[base]
        delta = raw[["annual", "sharpe", "dd", "ex3"]] - ref[["annual", "sharpe", "dd", "ex3"]]
        for batch in ["all", 0, 1, 2]:
            d = delta if batch == "all" else delta.loc[batch]
            c = changes[changes.code == tag]
            if batch != "all":
                c = c[c.batch == batch]
            check(len(c) == len(d), "tie count")
            better = (d.annual > 0) & (d.sharpe > 0) & (d.ex3 > 0)
            rows.append(
                dict(
                    code=tag,
                    parent=base,
                    batch=batch,
                    n=len(d),
                    annual_up=int((d.annual > 0).sum()),
                    sharpe_up=int((d.sharpe > 0).sum()),
                    trimmed_up=int((d.ex3 > 0).sum()),
                    three_up=int(better.sum()),
                    dd_within=int((d.dd >= -0.01).sum()),
                    joint=int((better & (d.dd >= -0.01)).sum()),
                    delta_annual=d.annual.mean(),
                    delta_sharpe=d.sharpe.mean(),
                    delta_dd=d.dd.mean(),
                    delta_trimmed=d.ex3.mean(),
                    retained=c.retained.mean(),
                    any_change=c.any_change.mean(),
                    none_retained=c.none_retained.mean(),
                )
            )
    z = pd.DataFrame(rows)
    z.to_csv(OUT / "audit/paired_diagnostics.csv", index=False)
    print(z[z.code == "B_ind_has_high_board"].to_string(index=False))


if __name__ == "__main__":
    main()
