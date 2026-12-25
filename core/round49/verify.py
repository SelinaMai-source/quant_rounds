"""Rebuild the reported statistics from the primary private daily ledgers."""

import numpy as np
import pandas as pd
from common import (
    OUT,
    V,
    YEARS,
    TIES,
    END,
    FIRST,
    PARAM,
    check,
    read,
    seal,
    sha,
    group_metric,
    decision,
)


def holm(p):
    ix = np.argsort(p, kind="stable")
    q = np.array(p, dtype=float)
    q[ix] = np.minimum(1.0, np.maximum.accumulate(q[ix] * np.arange(len(p), 0, -1)))
    return q


def uncertainty(returns, parents):
    # Resample trading dates, not the 90 correlated randomisations.
    pairs = list(parents)
    delta = np.array([returns[t] - returns[parents[t]] for t in pairs]).T
    size = len(delta)
    rng = np.random.default_rng(49012)
    means = []
    for batch in range(50):
        starts = rng.integers(0, size, (100, (size + 19) // 20))
        loc = ((starts[:, :, None] + np.arange(20)) % size).reshape(100, -1)[:, :size]
        counts = np.array([np.bincount(x, minlength=size) for x in loc])
        means.append((counts @ delta) / size)
    draws = np.vstack(means)
    estimate = delta.mean(0)
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    p = (1 + np.sum(draws - estimate >= estimate, axis=0)) / (len(draws) + 1)
    return pd.DataFrame(
        dict(
            code=pairs,
            parent=[parents[k] for k in pairs],
            daily_paired_log_bp=estimate * 10000,
            low95_bp=lo * 10000,
            high95_bp=hi * 10000,
            positive_one_sided=p,
            holm=holm(p),
        )
    )


def verify():
    lock = read(OUT / "development_lock.json")
    check(all(sha(OUT / path) == v for path, v in lock["files"].items()), "frozen file hashes")
    check(len(lock["approved"]) <= 3 and lock["validation_opened"] is False, "lock")
    dates = pd.DatetimeIndex(
        pd.read_parquet(V / "BASE_A/b0/nav.parquet", columns=["trade_date"]).trade_date
    )
    check(dates[0] == FIRST and dates[-1] == END and len(dates) == 1457, "session count")
    stop = 0
    ret = {}
    annual = []
    parents = {"BASE_AB_" + v: "BASE_" + k for k, v in PARAM.items()}
    parent_rows = []
    for stage in ["base", "stage1", "stage2"]:
        if stage == "stage2" and lock["phase2"] == 0:
            continue
        df = pd.read_csv(OUT / (stage + "_accounts.csv"), float_precision="round_trip")
        metadata = read(OUT / (stage + "_execution.json"))
        check(len(df) == metadata["count"], "count")
        for tag, group in df.groupby("code"):
            group = group.reset_index(drop=True)
            check(
                group.batch.tolist() == list(np.repeat(range(3), 30))
                and group.tie.tolist() == TIES * 3,
                "seeds",
            )
            src = V / tag / "assets.npz"
            check(sha(src) == metadata["nav"][tag], "book digest")
            data = np.load(src)["v"]
            check(
                data.shape == (90, 1457) and np.all(data[:, 0] == 300000.0), "daily asset count"
            )
            m = group_metric(data, dates)
            pd.testing.assert_frame_equal(
                group[m.columns], m, check_exact=False, atol=1e-12, rtol=1e-12
            )
            for b in range(3):
                book = pd.read_parquet(V / tag / f"b{b}/nav.parquet")
                check(
                    np.array_equal(book.total_asset, data[b * 30])
                    and dates.equals(pd.DatetimeIndex(book.trade_date)),
                    "detail",
                )
            yearly = group[[str(y) for y in YEARS]].values
            dropped = np.argsort(-yearly, kind="stable", axis=1)
            check(
                np.allclose(
                    np.power(
                        np.prod(1 + np.take_along_axis(yearly, dropped[:, 3:], axis=1), axis=1),
                        1 / 3,
                    )
                    - 1,
                    group.ex3,
                ),
                "trim",
            )
            for i, y in enumerate(YEARS):
                annual.append(
                    dict(
                        code=tag,
                        year=y,
                        mean=yearly[:, i].mean(),
                        dropped_count=int((dropped[:, :3] == i).sum()),
                        positive_count=int((yearly[:, i] > 0).sum()),
                    )
                )
            ret[tag] = np.diff(np.log(data), axis=1).mean(0)
            parent_rows.append(
                dict(
                    code=tag,
                    annual=m.annual.mean(),
                    sharpe=m.sharpe.mean(),
                    dd=m.dd.mean(),
                    ex3=m.ex3.mean(),
                    pass90=int(m.passed.sum()),
                )
            )
            stop += len(group)
    check(stop == lock["accounts"], "development count")
    sums = {r["code"]: r for r in parent_rows}
    for row in lock["candidates"]:
        tag = row["code"]
        parents[tag] = row["parent"]
        economic = all(
            all(decision(sums[tag], sums[parent]).values())
            for parent in [row["base"], row["parent"]]
        )
        check(row["eligible"] == (economic and row["clock"] == "close"), "gates mismatch")
        check(
            (tag in lock["approved"]) == (row["decision"] == "APPROVED_FOR_VALIDATION"),
            "admission",
        )
    dest = OUT / "audit"
    dest.mkdir(exist_ok=True)
    pd.DataFrame(annual).to_csv(dest / "years.csv", index=False)
    z = uncertainty(ret, parents)
    z.to_csv(dest / "paired.csv", index=False)
    seal(
        dest / "audit.json",
        dict(
            verified=stop,
            days=len(dates),
            nav_cells=stop * len(dates),
            comparisons=len(z),
            holm_positive=int((z.holm <= 0.05).sum()),
            block=20,
            draws=5000,
            confirmed_end=dates[-1],
            approved=lock["approved"],
            lock_sha256=sha(OUT / "development_lock.json"),
        ),
    )
    print(read(dest / "audit.json"))


if __name__ == "__main__":
    verify()
