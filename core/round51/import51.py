"""Verify read-only deliveries. Materialize only past values on frozen event keys."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from study51 import (
    base,
    V,
    OUT,
    LOCK,
    WIDE,
    EARLY,
    KEYS,
    END,
    FIRST,
    check,
    read,
    sha,
    seal,
    ROOT,
)


def verify(p, folder=False):
    check(
        not p.is_symlink()
        and not p.stat().st_mode & 0o222
        and not p.resolve().is_relative_to(ROOT)
        and (p.is_dir() if folder else p.is_file()),
        "external read-only path required",
    )


def project(x, p, info, name, start):
    verify(p)
    check(sha(p) == info["sha256"], "digest " + name)
    f = pq.ParquetFile(p)
    check(f.schema_arrow.names == ["date", "instrument_id", "value"], "schema")
    keys = pd.MultiIndex.from_frame(x[KEYS])
    seen = np.zeros(len(keys), bool)
    values = np.full(len(keys), np.nan)
    # Apply the cut in the scanner. No out-of-window values reach pandas.
    import pyarrow.dataset as ds

    filt = (ds.field("date") >= start) & (ds.field("date") <= END)
    for batch in ds.dataset(str(p), format="parquet").to_batches(
        filter=filt, batch_size=131072, use_threads=False
    ):
        z = batch.to_pandas()
        check(z.date.between(start, END).all(), "physical horizon")
        check(
            not z[["date", "instrument_id"]].isna().any().any()
            and not np.isinf(z.value).any(),
            "invalid rows",
        )
        index = keys.get_indexer(pd.MultiIndex.from_frame(z[["date", "instrument_id"]]))
        ii = index[index >= 0]
        check(not seen[ii].any() and len(ii) == len(np.unique(ii)), "duplicate key")
        values[ii] = z.value.to_numpy()[index >= 0]
        seen[ii] = True
    check(np.isfinite(values).any(), name)
    return values


def load(folder, required, keys, group):
    verify(folder, True)
    p = folder / "manifest.json"
    verify(p)
    report = read(p)
    entries = (
        report
        if isinstance(report, list)
        else report.get("files", report.get("factors", []))
    )
    result = {}
    records = {}
    for item in entries:
        full = item.get("factor_id", item.get("id", item.get("short_id")))
        name = full[:8]
        if required is not None and name not in required:
            continue
        check(
            len(name) == 8
            and all(i in "0123456789abcdef" for i in name)
            and name not in result,
            "unsafe id",
        )
        fn = item.get("file", full + ".parquet")
        check(
            fn in [full + ".parquet", name + ".parquet"] and Path(fn).name == fn,
            "flat file",
        )
        values = project(
            keys,
            folder / fn,
            item,
            name,
            FIRST if group != "events" else pd.Timestamp("2015-01-01"),
        )
        result[name] = values
        records[name] = dict(
            group=group,
            sha256=item["sha256"],
            manifest=sha(p),
            valid=int(np.isfinite(values).sum()),
        )
    if required is not None:
        check(set(result) == set(required), group)
    return result, records


def make(x, items, stage):
    check(not LOCK.exists(), "closed")
    z = x[KEYS].copy()
    receipt = {}
    for folder, ids, group in items:
        cols, r = load(folder, ids, z, group)
        check(set(cols).isdisjoint(z.columns), "duplicate delivery")
        for col, values in cols.items():
            z[col] = values
        receipt.update(r)
        print(group, len(cols), flush=True)
    if stage == "new":
        seal(
            OUT / "new_manifest_audit.json",
            dict(sha256=sha(items[0][0] / "manifest.json"), received=list(receipt)),
        )
    path = V / (stage + ".parquet")
    z.to_parquet(path, index=False)
    seal(
        OUT / (stage + "_receipt.json"),
        dict(inputs=receipt, sha256=sha(path), fields=list(receipt)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("market", "event", "new"):
        p.add_argument("--" + name + "-dir", type=Path)
    a = p.parse_args()
    if a.new_dir:
        make(base(), [(a.new_dir, None, "new")], "new")
    else:
        make(
            base(),
            [
                (a.market_dir, WIDE, "market"),
                (a.event_dir / "risk", EARLY[1:], "events"),
                (a.event_dir / "structure", EARLY[:1], "events"),
            ],
            "archive",
        )
