"""Use the existing ZyQuant normalizer on just the archived equity tables."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..stock_readonly import sha256_file
from .hermes import DATED_TABLES, REFERENCE_TABLES, supplement_table
from .io import END, SIGNAL_HISTORY_END, IncompleteInputs, calendar_index, copy_file, write_arrow_table, write_json


class ArchiveSnapshot:
    """Read the canonical tables emitted for the Round 27 data window."""

    def __init__(self, path, fingerprint, quality=None):
        self.path = path
        self.metadata = SimpleNamespace(as_of_date=END, dataset_id="round27-hermes-eod", fingerprint=fingerprint, quality=quality)

    def table(self, name, *, start=None, end=None, instruments=None, cutoff=None, fields=None):
        paths = sorted((self.path / name).rglob("*.parquet"))
        if not paths:
            raise IncompleteInputs(f"规范化快照缺少 {name}")
        frame = pd.concat((pd.read_parquet(path) for path in paths), ignore_index=True)
        if instruments is not None:
            frame = frame.loc[frame["instrument_id"].isin(instruments)]
        if "trade_date" in frame:
            dates = pd.to_datetime(frame["trade_date"]).dt.date
            if start is not None:
                frame = frame.loc[dates >= start]
            if end is not None:
                frame = frame.loc[dates <= end]
        if cutoff is not None and "known_at" in frame:
            known = pd.to_datetime(frame["known_at"]).dt.date
            frame = frame.loc[known.le(cutoff)]
        return frame if fields is None else frame[list(fields)]


def _covered(directory, expected):
    paths = sorted(directory.rglob("*.parquet"))
    if not paths:
        return False
    values = pd.concat((pd.read_parquet(path, columns=["trade_date"])["trade_date"] for path in paths), ignore_index=True)
    dates = pd.DatetimeIndex(pd.to_datetime(values).drop_duplicates()).sort_values()
    return dates.equals(expected)


def _filter_unmapped_money_flow(builder):
    # The historical Hermes money-flow publish also excludes source records
    # outside its resolved A-share security master before canonical mapping.
    discarded = 0
    for path in sorted((builder.raw / "mkt_equ_mf_new").rglob("*.parquet")):
        table = pq.read_table(path)
        securities = table["SECURITY_ID"]
        mapped = pa.array(list(builder.instrument_by_security), type=securities.type)
        kept = table.filter(pc.is_in(securities, value_set=mapped))
        discarded += table.num_rows - kept.num_rows
        if kept.num_rows != table.num_rows:
            # A hive read can add partition columns. The raw file supplies
            # those through its path, so preserve just the source columns.
            write_arrow_table(path, kept.select(pq.ParquetFile(path).schema_arrow.names))
    return discarded


def normalize_archive(inputs):
    from zyquant.connectors.hermes import HermesAcquisitionRequest, HermesCanonicalizer

    archive = inputs / "hermes_archive"
    supplement = inputs / "hermes_supplement"
    manifests = [archive / "manifest.json", supplement / "manifest.json"]
    if not all(path.is_file() for path in manifests):
        raise IncompleteInputs("先完成 Hermes 归档和补充表采集")
    archives, supplements = (json.loads(path.read_text(encoding="utf-8")) for path in manifests)
    if supplements["status"] != "ACQUIRED":
        raise IncompleteInputs(supplements["reason"])
    if archives["status"] != "COMPLETE":
        raise IncompleteInputs("Hermes EOD 归档交易日覆盖不齐")
    from hashlib import sha256

    fingerprint = sha256("".join(sha256_file(path) for path in manifests).encode()).hexdigest()
    job = HermesAcquisitionRequest(root=inputs, job_id=f"round27-{fingerprint[:12]}",
                                    start_date=SIGNAL_HISTORY_END, end_date=END,
                                    include_money_flow=True, include_limit_events=True,
                                    instrument_resolution_policy="drop_with_quality")
    builder = HermesCanonicalizer(job)
    expected = calendar_index(pd.read_parquet(inputs / "amazingdata" / "calendar.parquet"))
    quality_path = builder.root / "round27_normalization.json"
    required = ("daily_raw", "daily_post_adjusted", "daily_valuation", "daily_money_flow", "daily_limit_events")
    if quality_path.is_file() and all(_covered(builder.canonical / name, expected) for name in required):
        quality = json.loads(quality_path.read_text(encoding="utf-8"))
        return ArchiveSnapshot(builder.canonical, fingerprint, quality)
    # Split raw files in Arrow to keep the source decimal types and avoid boxing
    # every value into Python before the canonicalizer opens each month.
    periods = pd.period_range(SIGNAL_HISTORY_END, END, freq="M")
    for name in DATED_TABLES + ("mkt_limit_ind",):
        if name == "mkt_limit_ind":
            frame = supplement_table(supplement, name)
            frame["TRADE_DATE"] = pd.to_datetime(frame["TRADE_DATE"]).dt.date
            data = pa.Table.from_pandas(frame, preserve_index=False)
        else:
            data = pq.read_table(archive / f"{name}.parquet")
        dates = pc.cast(data["TRADE_DATE"], pa.date32())
        for period in periods:
            first = pa.scalar(period.start_time.date(), type=pa.date32())
            last = pa.scalar(period.end_time.date(), type=pa.date32())
            block = data.filter(pc.and_(pc.greater_equal(dates, first), pc.less_equal(dates, last)))
            if block.num_rows == 0:
                continue
            path = builder.raw / name / f"year={period.year}" / f"month={period.month:02d}" / f"part-{period}.parquet"
            write_arrow_table(path, block)
    for name in REFERENCE_TABLES:
        copy_file(builder.raw / name / "part-all.parquet", archive / f"{name}.parquet")

    builder._build_instruments()
    builder._build_special_treatment()
    builder._build_calendar()
    builder._build_universe()
    builder._build_actions()
    builder._build_industry()
    builder._build_share_capital()
    print("Hermes 日历、证券和行业数据已规范化", flush=True)
    if not all(_covered(builder.canonical / name, expected) for name in ("daily_raw", "daily_post_adjusted")):
        builder._build_market()
    if not _covered(builder.canonical / "daily_valuation", expected):
        builder._build_valuation()
    unmapped = _filter_unmapped_money_flow(builder)
    builder._build_money_flow()
    limit_quality = builder._build_limit_events()
    if not all(_covered(builder.canonical / name, expected) for name in required):
        raise IncompleteInputs("规范化后的 Hermes 表缺少交易日")
    quality = {"unmapped_money_flow_rows": unmapped,
               "unmapped_limit_event_rows": int(limit_quality["unknown_instrument_rows_dropped"])}
    write_json(quality_path, quality)
    print("Hermes 行情、资金流和封单事件已规范化", flush=True)
    return ArchiveSnapshot(builder.canonical, fingerprint, quality)
