"""Single additions fixed before returns, including time-ineligible diagnostics."""

from pathlib import Path
import pandas as pd
import numpy as np
from common import (
    BASES,
    BOTH,
    CANDIDATES,
    END,
    FAMILY,
    FIRST,
    FLOW,
    GAP,
    KEYS,
    OUT,
    V,
    check,
    eligible,
    parquet,
    read,
    seal,
    sha,
)
import argparse
from itertools import combinations
import pyarrow.parquet as pq


def daily(x, left, right):
    pair = x[["trade_date", left, right]].dropna()
    ranks = pair.groupby("trade_date")[[left, right]].rank()
    t = pair.trade_date
    z = ranks - ranks.groupby(t).transform("mean")
    sums = z.pow(2).groupby(t).sum()
    corr = (z[left] * z[right]).groupby(t).sum() / np.sqrt(sums[left] * sums[right]).replace(
        0, np.nan
    )
    corr = corr.where(pair.groupby(t).size() >= 3).dropna().clip(-1, 1)
    return dict(
        left=left,
        right=right,
        days=len(corr),
        mean_spearman=corr.mean(),
        mean_abs_spearman=corr.abs().mean(),
    )


def prepare(features, external):
    x = parquet(V / "base.parquet")
    new = features / "features.parquet"
    check(sha(new) == read(features / "features_audit.json")["sha256"], "invalid features")
    f = pd.read_parquet(new, filters=[("date", "<", END)]).rename(
        columns={"date": "trade_date"}
    )
    check(x[KEYS].equals(f[KEYS].sort_values(KEYS, ignore_index=True)), "projection keys")
    x = x.merge(f, on=KEYS, validate="1:1")
    path = external / "b940d799.parquet"
    check(
        not path.stat().st_mode & 0o222
        and list(pq.ParquetFile(path).schema.names) == ["date", "instrument_id", "value"],
        "external schema or permissions",
    )
    stamp = sha(path)
    check(stamp == read(external / "b940d799.json")["sha256"], "external digest")
    # Join only the development keys, without reading non-feature columns.
    keys = x[KEYS]
    raw = pd.read_parquet(path, filters=[("date", "<", END)]).rename(
        columns={"date": "trade_date", "value": "b940d799"}
    )
    ext = keys.merge(raw, how="left", on=KEYS, validate="1:1")
    del raw
    x = x.merge(ext, on=KEYS, validate="1:1").sort_values(KEYS, ignore_index=True)
    check(
        len(x) == len(keys)
        and x.trade_date.max() < END
        and not np.isinf(x[BOTH + CANDIDATES].to_numpy(float)).any(),
        "feature keys",
    )
    x.to_parquet(V / "expanded.parquet", index=False)
    seal(
        OUT / "feature_hashes.json",
        dict(b940d799=stamp, source_features=sha(new), expanded=sha(V / "expanded.parquet")),
    )
    x.groupby(x.trade_date.dt.year)[BOTH + CANDIDATES].agg(lambda z: z.notna().mean()).to_csv(
        OUT / "coverage.csv"
    )
    dev = x[x.trade_date >= FIRST]
    table = pd.DataFrame([daily(dev, a, b) for a, b in combinations(BOTH + CANDIDATES, 2)])
    table.to_csv(OUT / "correlations.csv", index=False)
    matrix = {frozenset([r.left, r.right]): r.mean_spearman for r in table.itertuples()}
    plan = {}
    checks = []
    for k, base in BASES.items():
        for f in CANDIDATES:
            values = {a: abs(matrix[frozenset([a, f])]) for a in base}
            corr = max(values.values())
            approved = all(eligible(c) for c in values.values())
            audit = "unverified_time" if f in FLOW else "open_price" if f in GAP else "close"
            code = k + "_" + f
            checks.append(
                dict(
                    code=code,
                    base=k,
                    added=f,
                    family=FAMILY[f],
                    clock=audit,
                    max_abs_mean=corr,
                    nearest=max(values, key=values.get),
                    eligible=approved,
                )
            )
            if approved:
                plan[code] = dict(
                    base=k, parent="BASE_" + k, features=base + [f], added=f, clock=audit
                )
    pd.DataFrame(checks).to_csv(OUT / "screen.csv", index=False)
    seal(OUT / "stage1_design.json", plan)
    print("admitted", len(plan), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--external-factor-dir", type=Path, required=True)
    cfg = p.parse_args()
    prepare(cfg.features, cfg.external_factor_dir)
