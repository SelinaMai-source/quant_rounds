"""Read the existing Hermes EOD export and supplement it from authorized sources."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pandas as pd

from ..paths import PROJECT_ROOT
from .io import END, IncompleteInputs, calendar_index, copy_file, file_entry, write_json, write_parquet

ARCHIVE = Path("/data1/Stock/data_live/inbox/batches")
STOCK_TOOLS = Path("/data1/Stock/tools")
DATED_TABLES = ("mkt_equd", "mkt_limit", "mkt_equd_adj_af", "mkt_equd_eval", "mkt_equd_eval_new", "mkt_equ_mf_new", "mkt_div_yield")
REFERENCE_TABLES = ("md_security", "md_sec_symbol", "md_sec_chg", "md_trade_cal", "md_sec_halt", "equ_inst_sstate",
                    "md_inst_type", "md_type", "equ_shares_change", "equ_free_shares", "equ_div_pit", "equ_splits", "equ_allot", "mkt_adjf_af")
EXCHANGES = {"XSHG": "SH", "XSHE": "SZ", "XBEI": "BJ"}
RAW_STOCK_KEYS = ["TRADE_DATE", "SECURITY_ID"]


def _paths(archive, table, pattern):
    return sorted(archive.glob(f"hermes-eod-*/raw/{table}/{pattern}"))


def _dated_table(archive, table, expected):
    parts = _paths(archive, table, "part-*.parquet")
    if not parts:
        raise IncompleteInputs(f"Hermes EOD 归档缺少 {table}")
    frames = []
    sources = []
    remaining = expected
    for path in reversed(parts):
        bounds = path.stem.removeprefix("part-").split("-")
        first, last = (pd.to_datetime(value, format="%Y%m%d") for value in bounds)
        needed = remaining[(remaining >= first) & (remaining <= last)]
        if needed.empty:
            continue
        deleted = path.with_name(path.name.replace("part-", "deleted-", 1))
        delivery = [path, deleted] if deleted.is_file() else [path]
        sources.extend(delivery)
        frame = pd.concat([pd.read_parquet(source) for source in delivery], ignore_index=True)
        frame["TRADE_DATE"] = pd.to_datetime(frame["TRADE_DATE"]).dt.normalize()
        frames.append(frame.loc[frame["TRADE_DATE"].isin(needed)])
        remaining = remaining.difference(pd.DatetimeIndex(frames[-1]["TRADE_DATE"].unique()))
        if remaining.empty:
            break
    if not frames:
        raise IncompleteInputs(f"Hermes EOD 归档 {table} 无所需交易日")
    raw = pd.concat(frames, ignore_index=True)
    raw = raw.sort_values("_version", kind="stable").drop_duplicates("ID", keep="last")
    raw = raw.loc[raw["_is_deleted"].eq(0)].sort_values(RAW_STOCK_KEYS).reset_index(drop=True)
    return raw, [str(path.relative_to(archive)) for path in sources]


def read_archive(root: Path, calendar: pd.DataFrame, archive: Path = ARCHIVE):
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    expected = calendar_index(calendar)
    coverage = []
    for table in DATED_TABLES:
        path = root / f"{table}.parquet"
        frame, partitions = _dated_table(archive, table, expected)
        missing = expected.difference(pd.DatetimeIndex(frame["TRADE_DATE"].unique()))
        write_parquet(path, frame)
        coverage.append({**file_entry(path, root, source="Hermes EOD server archive", date_column="TRADE_DATE"),
                         "partitions": partitions, "missing_sessions": [str(date.date()) for date in missing]})
        print(f"Hermes EOD {table}  {len(frame)} 行，缺 {len(missing)} 个交易日", flush=True)
    for table in REFERENCE_TABLES:
        available = _paths(archive, table, "part-all.parquet")
        if not available:
            raise IncompleteInputs(f"Hermes EOD 归档缺少 {table}")
        source = available[-1]
        path = root / f"{table}.parquet"
        copy_file(path, source)
        coverage.append({**file_entry(path, root, source="Hermes EOD server archive"),
                         "partitions": [str(source.relative_to(archive))]})
    status = "INCOMPLETE" if any(item.get("missing_sessions") for item in coverage) else "COMPLETE"
    result = {"status": status, "files": coverage}
    write_json(root / "manifest.json", result)
    return result


def close_limit_selection(root):
    market = pd.read_parquet(root / "mkt_equd.parquet", columns=[*RAW_STOCK_KEYS, "TICKER_SYMBOL", "EXCHANGE_CD", "CLOSE_PRICE", "TURNOVER_VOL"])
    limits = pd.read_parquet(root / "mkt_limit.parquet", columns=[*RAW_STOCK_KEYS, "LIMIT_UP_PRICE", "EXCHANGE_CD"])
    keys = [*RAW_STOCK_KEYS, "EXCHANGE_CD"]
    limits = limits.loc[limits["EXCHANGE_CD"].isin(EXCHANGES)].drop_duplicates(keys + ["LIMIT_UP_PRICE"])
    joined = market.merge(limits, on=keys, how="inner", validate="many_to_one")
    keep = (pd.to_numeric(joined["TURNOVER_VOL"]).gt(0)
            & pd.to_numeric(joined["LIMIT_UP_PRICE"]).gt(0)
            & pd.to_numeric(joined["CLOSE_PRICE"]).ge(pd.to_numeric(joined["LIMIT_UP_PRICE"]) - 0.0001))
    frame = joined.loc[keep].rename(columns={"TRADE_DATE": "trade_date", "LIMIT_UP_PRICE": "limit_up", "CLOSE_PRICE": "daily_close"}).copy()
    frame["instrument_id"] = frame["TICKER_SYMBOL"].astype(str).str.zfill(6) + "." + frame["EXCHANGE_CD"]
    frame["code"] = frame["TICKER_SYMBOL"].astype(str).str.zfill(6) + "." + frame["EXCHANGE_CD"].map(EXCHANGES)
    return frame[["trade_date", "instrument_id", "code", "limit_up", "daily_close"]].sort_values(["trade_date", "instrument_id"])


def _module(name):
    filename = f"{name}.py"
    packaged = PROJECT_ROOT / "tools" / filename
    path = packaged if packaged.is_file() else STOCK_TOOLS / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def supplement(root):
    """Use the existing ClickHouse extractor or a ZyQuant read-only MySQL session."""
    from zyquant.connectors.hermes import HermesCredentials, HermesMySQLClient

    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    existing = root / "manifest.json"
    if existing.is_file():
        manifest = json.loads(existing.read_text(encoding="utf-8"))
        if manifest["status"] == "ACQUIRED" and all((root / entry["path"]).is_file() for entry in manifest["files"]):
            return manifest
    clickhouse = [os.getenv(f"HERMES_CLICKHOUSE_{key}") for key in ("URL", "USER", "PASSWORD")]
    mysql = all(os.getenv(f"HERMES_MYSQL_{key}") for key in ("HOST", "USER", "PASSWORD"))
    if not all(clickhouse) and not mysql:
        reason = "需要 Hermes 只读查询 equ_h2l_factor_t1（PCV、BCVP_15MIN）及 mkt_limit_ind（封单和行业封板事件）"
        result = {"status": "BLOCKED", "reason": reason, "affected_strategies": 6}
        write_json(root / "manifest.json", result)
        return result

    start = pd.Timestamp("2026-06-01")
    months = pd.period_range(start, END, freq="M")
    entries = []
    if all(clickhouse):
        extractor = _module("extract_first_board_microstructure_clickhouse")
        queries = {
            "stock_microstructure": extractor.STOCK_QUERY,
            "mkt_limit_ind": "SELECT * FROM hermes.mkt_limit_ind WHERE TRADE_DATE BETWEEN '{start}' AND '{end}'",
        }
        for month in months:
            first, last = max(month.start_time.date(), start.date()), min(month.end_time.date(), END)
            for table, query in queries.items():
                path = root / f"{table}-{month}.tsv"
                if not path.is_file():
                    extractor._query(*clickhouse, query.format(start=first, end=last), path)
                entries.append(file_entry(path, root, source="Hermes ClickHouse"))
    else:
        client = HermesMySQLClient(HermesCredentials.from_env())
        client.scalar("SELECT 1")
        queries = {
            "stock_microstructure": "SELECT TRADE_DATE AS trade_date, TICKER_SYMBOL AS ticker_symbol, PCV, BCVP_15MIN, UPDATE_TIME AS source_updated_at FROM equ_h2l_factor_t1 WHERE TRADE_DATE BETWEEN %s AND %s",
            "mkt_limit_ind": "SELECT * FROM mkt_limit_ind WHERE TRADE_DATE BETWEEN %s AND %s",
        }
        for month in months:
            first, last = max(month.start_time.date(), start.date()), min(month.end_time.date(), END)
            for table, query in queries.items():
                path = root / f"{table}-{month}.parquet"
                if not path.is_file():
                    batches = [pd.DataFrame(batch) for batch in client.rows(query, (first, last))]
                    table_frame = pd.concat(batches, ignore_index=True) if batches else pd.DataFrame()
                    write_parquet(path, table_frame)
                entries.append(file_entry(path, root, source="Hermes MySQL"))
    result = {"status": "ACQUIRED", "files": entries}
    write_json(root / "manifest.json", result)
    return result


def supplement_table(root, name):
    paths = sorted(root.glob(f"{name}-*.parquet")) + sorted(root.glob(f"{name}-*.tsv"))
    if not paths:
        raise IncompleteInputs(f"Hermes 补充表 {name} 尚未采集")
    return pd.concat((pd.read_parquet(path) if path.suffix == ".parquet"
                      else pd.read_csv(path, sep="\t", dtype={"TICKER_SYMBOL": str, "ticker_symbol": str, "LIMIT_TYPE": str}, na_values=[r"\N"])
                      for path in paths), ignore_index=True)
