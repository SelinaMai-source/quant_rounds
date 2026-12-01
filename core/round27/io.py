"""Round 27 paths and atomic artifact I/O."""

from __future__ import annotations

import json
import os
import shutil
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import pyarrow.parquet as pq

from ..paths import RESULT_ROOT
from ..stock_readonly import sha256_file

ROOT = RESULT_ROOT / "round27"
START = date(2026, 7, 1)
END = date(2026, 11, 30)
SIGNAL_HISTORY_END = date(2026, 6, 1)
SNAPSHOT_END = date(2026, 7, 24)
INITIAL_CASH = 300_000.0
MONTH_COUNTS = {"2026-07": 23, "2026-08": 21, "2026-09": 21, "2026-10": 17, "2026-11": 21}
KEYS = ["signal_date", "instrument_id"]


class IncompleteInputs(RuntimeError):
    """The evidence is insufficient to produce an official comparison."""


def _publish(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_text(path, content):
    _publish(path, lambda temporary: temporary.write_text(content, encoding="utf-8"))


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def write_parquet(path, frame):
    _publish(path, lambda temporary: frame.to_parquet(temporary, index=False))


def write_arrow_table(path, table):
    _publish(path, lambda temporary: pq.write_table(table, temporary))


def copy_file(path, source):
    _publish(path, lambda temporary: shutil.copyfile(source, temporary))


def calendar_index(frame):
    index = pd.DatetimeIndex(pd.to_datetime(frame["trade_date"], errors="raise")).normalize()
    if not index.is_unique or index.hasnans or not index.is_monotonic_increasing:
        raise IncompleteInputs("交易日历含重复、缺失或乱序日期")
    return index


def target_calendar(frame):
    index = calendar_index(frame)
    index = index[(index >= pd.Timestamp(START)) & (index <= pd.Timestamp(END))]
    counts = pd.Series(index.to_period("M").astype(str)).value_counts().to_dict()
    if counts != MONTH_COUNTS or index[0].date() != START or index[-1].date() != END:
        raise IncompleteInputs(f"评价窗交易日不齐或超范围：{counts}")
    return index


def file_entry(path, root, *, source, date_column=None):
    record = {
        "path": str(path.relative_to(root)),
        "source": source,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    if path.suffix == ".parquet":
        record["rows"] = pq.ParquetFile(path).metadata.num_rows
        if date_column is not None:
            dates = pd.to_datetime(pd.read_parquet(path, columns=[date_column])[date_column]).dropna()
            record["first_date"] = dates.min().date().isoformat() if len(dates) else None
            record["last_date"] = dates.max().date().isoformat() if len(dates) else None
    return record
