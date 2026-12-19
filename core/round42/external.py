"""Validate a sealed, unlabelled daily data delivery at the CLI boundary."""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from core.round40.contract import KEY, PERIODS, ROOT, digest, read, require

COLS = ["date", "instrument_id", "value"]
SCHEMA = pa.schema(zip(COLS, (pa.timestamp("ns"), pa.string(), pa.float64()), strict=True))


def _file(path):
    s = path.lstat()
    require(
        path.is_file()
        and not path.is_symlink()
        and s.st_nlink == 1
        and s.st_uid == os.getuid()
        and s.st_mode & 0o777 == 0o444,
        "Unsealed file",
    )
    return path


def inspect(directory: Path):
    d = directory.resolve(strict=True)
    require(
        not d.is_relative_to(ROOT)
        and not directory.is_symlink()
        and d.is_dir()
        and d.stat().st_uid == os.getuid()
        and not d.stat().st_mode & 0o222,
        "External sealed directory required",
    )
    receipt = _file(d / "manifest.json")
    src = read(receipt)
    require(
        src["version"] == 1
        and src["columns"] == COLS
        and src["origin"] == "daily_close"
        and src["orientation"] == "positive training IC rank"
        and src["train_end"] == "2021-12-31"
        and src["validation_end"] == "2023-12-31",
        "Unexpected orientation, timing or schema",
    )
    names = {"manifest.json"}
    fields = {}
    for row in src["files"]:
        key = row["id"]
        require(
            re.fullmatch("[0-9a-f]{16}", key)
            and key not in fields
            and row["file"] == key + ".parquet",
            "Unsafe or duplicate identifier",
        )
        names.add(row["file"])
        path = _file(d / row["file"])
        f = pq.ParquetFile(path)
        require(
            f.schema_arrow.equals(SCHEMA)
            and f.metadata.num_rows == row["rows"]
            and [row["first"], row["last"]] == PERIODS["full"]
            and row["verified_overlap"] > 0
            and digest(path) == row["sha256"],
            "Invalid data receipt",
        )
        fields[key] = {k: row[k] for k in ("sha256", "rows", "finite", "verified_overlap")}
    require(names == {p.name for p in d.iterdir()} and fields, "Unexpected delivery contents")
    return {
        "manifest_sha256": digest(receipt),
        "factors": fields,
        "requests": src["transport_attempts"],
        "candidate_attempts": src["candidate_attempts"],
    }


def load(directory, frozen, target=None):
    """With a target, materialize only the purged development slice."""
    require(inspect(directory) == frozen, "External input changed")
    filters = None
    if target is not None:
        end = target.get_level_values(0).max()
        require(
            target.names == KEY and target.is_unique and end <= pd.Timestamp(PERIODS["dev"][1]),
            "Invalid development keys",
        )
        filters = [("date", "<=", end)]
    first = None
    columns = {}
    for key, info in frozen["factors"].items():
        path = _file(directory / (key + ".parquet"))
        table = pq.read_table(path, filters=filters)
        dates, ids, values = (table.column(i).combine_chunks() for i in range(3))
        require(not dates.null_count and not ids.null_count, "Missing keys")
        if first is None:
            first = dates, ids
            idx = pd.MultiIndex.from_arrays([dates.to_numpy(), ids.to_pandas()], names=KEY)
            require(
                idx.is_unique and idx.is_monotonic_increasing, "Duplicate or unordered keys"
            )
            require(idx[0][0] == pd.Timestamp(PERIODS["full"][0]), "Start")
            days = idx.levels[0]
            require(days.equals(days.normalize()), "Intraday keys")
            if target is not None:
                take = idx.get_indexer(target)
            else:
                require(idx[-1][0] == pd.Timestamp(PERIODS["full"][1]), "End")
        else:
            require(dates.equals(first[0]) and ids.equals(first[1]), "Panel key mismatch")
        v = values.to_numpy(zero_copy_only=False)
        require(not np.isinf(v).any(), "Infinite value")
        if target is not None:
            columns[key] = np.where(take >= 0, v[take], np.nan)
        else:
            require(
                len(v) == info["rows"] and np.isfinite(v).sum() == info["finite"], "Coverage"
            )
            columns[key] = v
    return pd.DataFrame(columns, index=target if target is not None else idx, copy=False)
