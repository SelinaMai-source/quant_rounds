"""Local source and clock audit. Inspect development facts, then only archive metadata.

Run with python -m core.round44.inventory. Only --probe-sdk launches a dedicated time-limited worker for six historical, single-day reads. The inventory uses neither labels nor ranks.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib import metadata, util
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from core.paths import RESULT_ROOT, SNAPSHOT_RELATIVE, STOCK_ROOT
from core.round7.contract import FIVE_FEATURES, TEN_PANEL

OUT = RESULT_ROOT / "round44"
SNAP = STOCK_ROOT / SNAPSHOT_RELATIVE
SOURCES = STOCK_ROOT / "data" / "source_snapshots"
SDK = Path.home() / "AmazingData"
RAW = SDK / "data" / "amazingdata_raw"
YEARS = range(2018, 2024)
START, END = "2018-01-02", "2023-12-29"
WINDOW = f"trade_date BETWEEN DATE '{START}' AND DATE '{END}'"
NA = "DATA_UNAVAILABLE"
DAILY = {
    "daily_money_flow": [
        "net_inflow_l",
        "net_inflow_xl",
        "net_in_open",
        "net_in_close",
        "turnover_value",
        "net_inflow_s",
        "net_inflow_m",
        "retail_net_inflow",
        "main_net_inflow",
        "inflow_xl",
        "outflow_xl",
    ],
    "daily_margin": [
        "financing_balance",
        "financing_buy_value",
        "financing_repayment_value",
        "securities_lending_balance_volume",
        "securities_lending_sell_volume",
        "securities_lending_balance_value",
        "margin_balance",
    ],
    "daily_limit_events": [
        "first_limit_value",
        "last_limit_value",
        "close_limit_value",
        "max_limit_value",
        "close_limit_volume",
        "first_limit_time_seconds",
        "last_limit_time_seconds",
    ],
    "daily_intraday_factors": [
        "hour1_turnover_rate",
        "overnight_turnover_rate",
        "average_trade_inflow_ratio",
        "average_trade_net_inflow_ratio",
        "price_volume_corr",
        "buy_illiquidity",
        "volume_weighted_entropy",
    ],
    "daily_valuation": ["circulating_market_cap", "free_float_market_cap", "turnover_rate"],
}
FLOW = {
    "flow_xl_l_spread": ["net_inflow_xl", "net_inflow_l"],
    "flow_open_share": ["net_in_open"],
    "flow_close_share": ["net_in_close"],
}
METHODS = {
    "query_kline": "3.5.4.2",
    "query_snapshot": "3.5.4.1",
    "get_margin_detail": "3.5.8.2",
    "get_long_hu_bang": "3.5.9.1",
    "get_block_trading": "3.5.9.2",
}
CLOCK = "available_at=max(trade_date,source_updated_at_Asia/Shanghai_date)"


def connect():
    db = duckdb.connect(
        ":memory:", config={"threads": "6", "temp_directory": "", "memory_limit": "5GB"}
    )
    db.execute("set TimeZone = 'UTC'")
    return db


def files(paths):
    paths = [str(p) for p in paths]
    if not paths:
        raise FileNotFoundError("Missing development partitions")
    return f"read_parquet({paths!r}, hive_partitioning=false, union_by_name=true)"


def years(table):
    return files(
        p for year in YEARS for p in sorted((SNAP / table / f"year={year}").rglob("*.parquet"))
    )


def records(db, sql):
    cur = db.execute(sql)
    names = [column[0] for column in cur.description]
    return [dict(zip(names, row)) for row in cur.fetchall()]


def totals(rows):
    return {k: sum(row[k] for row in rows) for k in rows[0] if k != "year"}


def init(db):
    db.execute(f"""CREATE TEMP TABLE cal AS
        SELECT d,lead(d) OVER (ORDER BY d) nxt
        FROM (SELECT DISTINCT trade_date d FROM {years("trade_calendar")}
              WHERE exchange IN ('XSHE','XSHG') AND {WINDOW})""")
    db.execute(f"""CREATE TEMP TABLE keys AS
        SELECT d,nxt,instrument_id FROM {files([TEN_PANEL / "candidate_panel.parquet"])}
        LEFT JOIN cal ON trade_date=cal.d WHERE {WINDOW}""")
    n, k, missing = db.execute(
        "SELECT count(*),count(distinct (d,instrument_id)),count(*) filter(d is null or instrument_id is null) FROM keys"
    ).fetchone()
    if n != k or missing or not n:
        raise ValueError("Invalid signal key set")
    db.execute(f"""CREATE TEMP TABLE market AS
        SELECT trade_date d,instrument_id,close >= limit_up - 0.0001 AND limit_up>0 AS sealed
        FROM {years("daily_raw")} WHERE {WINDOW} AND paused=false AND volume>0""")
    return records(
        db,
        """SELECT year(d) AS year,count(*) AS candidates,count(distinct d) AS candidate_days,
        count(nxt) AS before_next_open_denominator FROM keys GROUP BY ALL ORDER BY 1""",
    )


def audit_day(db, table, source):
    fields = DAILY[table]
    extra = " AND limit_type='up'" if table == "daily_limit_events" else ""
    # The UTC clock is pinned above. This fixed local offset is valid over the entire study.
    db.execute(f"""CREATE OR REPLACE TEMP TABLE attached AS WITH daily AS (
        SELECT trade_date AS d, instrument_id, available_at,
        source_updated_at::timestamp+interval 8 hour AS upd,{",".join(fields)}
        FROM {source} WHERE {WINDOW}{extra}
    ), attached AS (
        SELECT *, available_at=d AND upd>=d AND upd<d+INTERVAL 1 DAY AS eod,
        available_at BETWEEN d AND nxt AND upd>=d AND upd<nxt+TIME '09:25:00' AS before_next
        FROM keys LEFT JOIN daily USING(d,instrument_id))
        SELECT * FROM attached""")
    if db.execute(
        "select (select count(*) from attached) != (select count(*) from keys)"
    ).fetchone()[0]:
        raise ValueError("Duplicate source keys")
    expressions = []
    if table == "daily_money_flow":
        for name, cols in FLOW.items():
            valid = " AND ".join(f"isfinite({c})" for c in cols)
            expressions.append(
                f"count(*) FILTER(eod AND isfinite(turnover_value) AND turnover_value>0 AND {valid}) AS {name}"
            )
    suffix = "," + ",".join(expressions) if expressions else ""
    by = records(
        db,
        f"""SELECT year(d) AS year,count(*) AS candidates,
        count(available_at) AS dated,count(upd) AS updated,
        count(*) FILTER(available_at=d) AS same_date,
        count(*) FILTER(eod AND upd<=d+TIME '15:00:00') AS by_close,
        count(*) FILTER(eod) AS by_eod,count(*) FILTER(before_next) AS by_next_0925,
        count(*) FILTER(available_at<>greatest(d,upd::date)) AS date_rule_mismatches
        {suffix} FROM attached GROUP BY ALL ORDER BY 1""",
    )
    details = []
    for c in fields:
        details.extend(
            [
                f"count(*) FILTER(isfinite({c})) AS raw_{c}",
                f"count(*) FILTER(eod AND isfinite({c})) AS clean_{c}",
            ]
        )
    counts = records(db, f"SELECT {','.join(details)} FROM attached")[0]
    return {
        "years": by,
        "total": totals(by),
        "fields": {
            c: {"finite": counts["raw_" + c], "eod": counts["clean_" + c]} for c in fields
        },
    }


def aggregate_bars(db, source):
    # Both time columns in the archive are UTC. Map to the start of the local trading day.
    db.execute(f"""CREATE OR REPLACE TEMP TABLE bars AS
        WITH mins AS (
            SELECT trade_date d,instrument_id,
              epoch_ns(bar_time)-epoch_ns(trade_date)+28800000000000 AS ns,
              epoch_ns(event_available_at)-epoch_ns(trade_date)+28800000000000 AS avail,
              isfinite(open) AND isfinite(high) AND isfinite(low) AND isfinite(close)
                AND isfinite(amount) AND isfinite(volume) AND low>0 AND low<=high
                AND close BETWEEN low AND high AND open BETWEEN low AND high
                AND amount>=0 AND volume>=0 AS valid
            FROM {source} WHERE {WINDOW}
        ), grouped AS (
            SELECT d,instrument_id,count(*) AS n,count(distinct ns) AS uniq,
                count(*) FILTER(ns%60000000000=0 AND (ns//60000000000 BETWEEN 570 AND 689 OR ns//60000000000 BETWEEN 780 AND 899)) AS slots,
                count(*) FILTER(avail=54000000000000 AND ns+60000000000<=avail) AS at_close,
                count(*) FILTER(valid) AS clean
            FROM mins GROUP BY d,instrument_id)
        SELECT *,n=240 AND uniq=240 AND slots=240 AND at_close=240 AS grid,
            n=240 AND uniq=240 AND slots=240 AND at_close=240 AND clean=240 AS usable
        FROM grouped""")


def minutes(db):
    archives = sorted(SOURCES.glob("amazingdata-cn-a-close-limit-min1-*"))
    meta = []
    for archive in archives:
        d = json.loads((archive / "manifest.json").read_text())
        meta.append(
            {
                **{
                    k: d[k]
                    for k in ("start_date", "end_date", "fingerprint", "selection_policy")
                },
                **{
                    k: d["quality"][k]
                    for k in ("minute_rows", "selection_rows", "approved_close_exception_count")
                },
            }
        )
    paths = [
        p
        for archive in archives
        for y in YEARS
        for p in (archive / "minute_bars").glob(f"trade_date={y}-*/part.parquet")
    ]
    selected = files(
        p
        for a in archives
        for y in YEARS
        for p in (a / f"selection/year={y}").glob("*.parquet")
    )
    db.execute(
        f"CREATE TEMP TABLE selected AS SELECT trade_date d,instrument_id FROM {selected} WHERE {WINDOW}"
    )
    aggregate_bars(db, files(paths))
    annual = records(
        db,
        """WITH m AS (
        SELECT year(d) AS y,count(*) AS market_keys,count(distinct instrument_id) AS market_names,
        count(*) FILTER(sealed) AS close_limit_keys FROM market GROUP BY ALL
        ), counts AS (
        SELECT year(d) AS y,count(distinct d) AS days,count(*) AS events,
            sum(n) AS minute_rows,sum(at_close) AS end_stamped,
            count(*) FILTER(grid) AS complete_events,count(*) FILTER(usable) AS valid_events
            FROM bars GROUP BY ALL
        ), k AS (
        SELECT year(d) AS y,count(*) AS candidates,sum(n) AS candidate_rows,
            count(n) AS matched,count(*) FILTER(grid) AS complete_candidates,
            count(*) FILTER(usable) AS valid_candidates FROM keys LEFT JOIN bars USING(d,instrument_id) GROUP BY ALL
        )
        SELECT y AS year,* EXCLUDE(y) FROM counts JOIN k USING(y) JOIN m USING(y) ORDER BY y""",
    )
    comparisons = records(
        db,
        """SELECT
        (SELECT count(*) FROM selected ANTI JOIN bars USING(d,instrument_id)) AS unmaterialized,
        (SELECT count(*) FROM bars ANTI JOIN selected USING(d,instrument_id)) AS outside_selection,
        (SELECT count(*) FROM bars ANTI JOIN (SELECT * FROM market WHERE sealed) USING(d,instrument_id)) AS outside_close_limit,
        (SELECT count(*) FROM (SELECT * FROM market WHERE sealed) ANTI JOIN bars USING(d,instrument_id)) AS missing_close_limit""",
    )[0]
    total = totals(annual)
    total.pop("market_names")
    return {
        "scope": "All traded A-share close-limit events, not a full-market minute panel",
        "manifest": meta,
        "years": annual,
        "total": total,
        "selection_check": comparisons,
        "status": "PIT_CLOSE_EVENT_ONLY",
        "client_receipt": NA,
        "grid": "Asia/Shanghai 09:30–11:29 and 13:00–14:59 at one-minute spacing. Each final bar must end by the recorded event clock at 15:00.",
        "fields": [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "amount",
            "bar_time",
            "event_available_at",
        ],
    }


def history_metadata():
    # Footer counts only, including later years. Never read any values for this fallback source.
    def footer(p):
        md = pq.read_metadata(p)
        names = md.schema.names
        return md.num_rows, "available_at" in names or "event_available_at" in names

    annual = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for part in sorted((RAW / "kline_min1" / "parts").glob("year=*")):
            paths = list(part.glob("*.parquet"))
            obs = list(pool.map(footer, paths))
            annual.append(
                {
                    "year": int(part.name.split("=")[1]),
                    "files": len(paths),
                    "minute_rows": sum(r for r, _ in obs),
                    "files_with_visibility_clock": sum(int(ok) for _, ok in obs),
                }
            )
    return {
        "status": NA,
        "years": annual,
        "reason": "No uniform visibility timestamp or stable cross-sectional scope.",
    }


def audit_micro(db):
    source = files(
        p
        for root in SOURCES.glob("hermes-first-board-microstructure-*")
        for p in (root / "daily_microstructure").glob("*.parquet")
    )
    fields = [
        "h1_auction_volume_ratio",
        "h1_consistent_sell_ratio",
        "h4_smart_money_price",
        "h4_volume_order_imbalance",
        "h4_informed_buy_close_ratio",
        "fb_touch_count",
    ]
    finite = ",".join(f"count(*) FILTER(isfinite({c})) AS {c}" for c in fields)
    row = records(
        db,
        f"""WITH micro AS (
        SELECT trade_date::date d, instrument_id, source_updated_at, {",".join(fields)} FROM {source} WHERE {WINDOW}
        ) SELECT count(source_updated_at) AS rows_with_update,
        count(*) FILTER(try_cast(source_updated_at AS date)<=d) AS update_date_not_later,{finite}
        FROM keys LEFT JOIN micro USING (d,instrument_id)""",
    )[0]
    return {
        "status": NA,
        **row,
        "reason": "Only an unzoned source update string. No individual publication timestamp or raw order ledger.",
    }


PROBE_DAYS = {20180323: "300624.SZ", 20220401: "000965.SZ", 20231024: "603178.SH"}
PUBLIC_FIELDS = {
    "TRADE_DATE",
    "MARKET_CODE",
    "TRADER_NAME",
    "BUY_AMOUNT",
    "SELL_AMOUNT",
    "FLOW_MARK",
    "REASON_TYPE",
    "TOTAL_AMOUNT",
    "BORROW_MONEY_BALANCE",
    "PURCH_WITH_BORROW_MONEY",
    "SEC_LENDING_BALANCE",
    "SEC_LENDING_BALANCE_VOLUME",
    "MARGIN_TRADE_BALANCE",
    "SALES_OF_BORROWED_SEC",
    "AVAILABLE_AT",
    "PUBLISH_TIME",
    "PUBLISH_DATE",
    "UPDATE_TIME",
    "DISCLOSURE_TIME",
}


def sanitize_sample(data, stamp):
    """No identifiers, balances, vendor messages or unexpected field names leave the worker."""
    tables = list(data.values()) if isinstance(data, dict) else [data]
    frames = [x for x in tables if isinstance(x, pd.DataFrame) and not x.empty]
    if not frames:
        return {"status": "EMPTY" if isinstance(data, (dict, pd.DataFrame)) else "NO_TABLE"}
    all_fields = set()
    count = 0
    for x in frames:
        fields = {str(k).upper(): k for k in x.columns}
        if "TRADE_DATE" not in fields:
            return {"status": "MISSING_DATE"}
        dates = x[fields["TRADE_DATE"]].astype(str).str.replace(r"[-/]", "", regex=True).str[:8]
        if not dates.eq(str(stamp)).all():
            return {"status": "REJECTED_DATE"}
        count += len(x)
        all_fields.update(fields)
    return {
        "status": "OK",
        "rows": count,
        "fields": sorted(PUBLIC_FIELDS & all_fields),
        "column_count": len(all_fields),
        "timestamp_like_fields": sum(
            int(bool(re.search("TIME|_AT$|PUBLISH|RELEASE|DISCLOS", k))) for k in all_fields
        ),
    }


def worker(fd):
    os.umask(0o077)
    result = {"connection": "FAILED", "samples": []}
    try:
        import AmazingData as ad
        from dotenv import dotenv_values

        values = dotenv_values(SDK / ".env", interpolate=False)
        auth = {
            k: values["AMAZINGDATA_" + k.upper()]
            for k in ("username", "password", "host", "port")
        }
        auth["port"] = int(auth["port"])
        if ad.login(**auth):
            result["connection"] = "OK"
            try:
                info = ad.InfoData()
                for stamp, code in PROBE_DAYS.items():
                    if not 20180102 <= stamp <= 20231229:
                        raise ValueError("Out-of-scope probe")
                    symbols = [code, "600000.SH", "000001.SZ"]
                    for method in ["get_long_hu_bang", "get_margin_detail"]:
                        item = {"date": stamp, "symbols": len(symbols), "method": method}
                        try:
                            # Manual 4.4.1: never mix the date pair with the independent cache pair.
                            data = getattr(info, method)(
                                symbols, begin_date=stamp, end_date=stamp
                            )
                            item.update(sanitize_sample(data, stamp))
                        except Exception:  # noqa: BLE001 - never disclose third-party error text
                            item["status"] = "SDK_ERROR"
                        result["samples"].append(item)
            finally:
                if callable(getattr(ad, "logout", None)):
                    ad.logout(auth["username"])
    except Exception:  # noqa: BLE001 - never disclose third-party error text
        result["status"] = "INTERRUPTED"
    os.write(fd, json.dumps(result).encode())


def probe():
    private = OUT / "private"
    private.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=private) as work:
        env = {
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
            "TMPDIR": work,
        }
        rd, wr = os.pipe()
        try:
            with os.fdopen(rd, "rb") as stream, os.fdopen(wr, "wb"):
                task = subprocess.run(
                    [sys.executable, "-B", "-m", "core.round44.inventory", "--worker", str(wr)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    cwd=work,
                    env=env,
                    pass_fds=(wr,),
                    timeout=75,
                    check=False,
                    umask=0o077,
                )
                if task.returncode:
                    return {"connection": "WORKER_FAILED", "samples": []}
                os.set_blocking(rd, False)
                return json.loads(stream.read(8192))
        except subprocess.TimeoutExpired:
            return {"connection": "TIMEOUT", "samples": []}


def summarize_probe(inspection):
    if not inspection:
        return ["本次仅核查本地手册和模块。网络抽检需单独指定 --probe-sdk。"]
    lines = [
        f"只读抽检连接状态 {inspection['connection']}。每个日期为 3 个指定证券，起止日相同。按手册 4.4.1 只使用日期组，不调用无界缓存。仅记录合计行数和字段存在性，不导出席位、余额或证券明细。",
        "",
        "| 交易日 | 方法 | 状态 | 当日返回行 | 疑似时点列数 | 关键列 |",
        "|---|---|---|---:|---:|---|",
    ]
    for a in inspection["samples"]:
        fields = ", ".join(k for k in a.get("fields", []) if k != "MARKET_CODE")
        lines.append(
            f"| {a['date']} | {a['method']} | {a['status']} | {a.get('rows', '—')} | {a.get('timestamp_like_fields', '—')} | {fields or '—'} |"
        )
    lines.extend(
        [
            "",
            "返回历史明细只能证明这些证券在抽检日的接口可用性。交易日不能证明历史披露或送达时刻，未获时点证明的接口字段均为 DATA_UNAVAILABLE。",
        ]
    )
    return lines


def sdk_scan():
    """Check the local manual and installed package without loading SDK runtime state."""
    manual = next(SDK.glob("*开发手册.pdf"), None)
    text = ""
    if manual and shutil.which("pdftotext"):
        text = subprocess.run(
            ["pdftotext", "-layout", str(manual), "-"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    package = util.find_spec("AmazingData")
    files = (
        [] if not package else list((Path(package.origin).parent / "query_api").glob("*.py*"))
    )
    signatures = b" ".join(f.read_bytes() for f in files if f.is_file())
    sdk_version = metadata.version("AmazingData") if package else None
    return {
        "package": sdk_version,
        "calls": 0,
        "manual_sha256": sha256(manual.read_bytes()).hexdigest() if manual else None,
        "methods": {
            name: {
                "manual_section": section,
                "documented": bool(re.search("函数接口[：:]\\s*" + name, text)),
                "name_in_installed_query_api": name.encode() in signatures,
            }
            for name, section in METHODS.items()
        },
        "client_receipt": NA,
        "historical_entitlement": "UNVERIFIED",
        "limitations": "Function names and date parameters do not prove server coverage, entitlement or historical delivery.",
    }


def supplemental(db):
    # Use only classification labels, no securities or records disclosed.
    types = {}
    for table, col in (
        ("industry_membership", "classification"),
        ("universe_membership", "universe_id"),
    ):
        source = files(sorted((SNAP / table).glob("*.parquet")))
        types[table] = [
            r[0]
            for r in db.execute(f"""SELECT DISTINCT {col} FROM {source}
            WHERE known_at <= DATE '{END}' AND effective_from <= DATE '{END}' ORDER BY 1""").fetchall()
        ]
    extra = {}
    for key in ["holder_num", "block_trading", "long_hu_bang", "margin_detail"]:
        paths = list((RAW / key).glob("all.parquet"))
        extra[key] = {
            "consolidated_files": len(paths),
            "rows": sum(pq.read_metadata(p).num_rows for p in paths),
        }
    return {
        "classifications": types,
        "additional_archive_footers": extra,
        "long_hu_bang": NA,
        "concept_membership": NA,
        "order_ledger": NA,
        "strict_release_of_official_auction": NA,
        "notes": "No dated concept change ledger, verified seat publication feed or order stream in the audited directories. Industry classification, block trades and auction snapshots are different datasets.",
    }


def audit():
    manifest = json.loads((SNAP / "manifest.json").read_text())
    normalization = manifest["lineage"]["normalization"]
    with connect() as db:
        denominator = init(db)
        daily = {}
        for table in DAILY:
            source = normalization.get(table, {})
            if table != "daily_valuation" and source.get("pit_rule") != CLOCK:
                raise ValueError("Unexpected snapshot clock contract")
            item = audit_day(db, table, years(table))
            item["clock"] = source.get(
                "pit_rule", "available_at=trade_date does not prove publication"
            )
            item["manifest"] = {
                k: source[k]
                for k in ("start_date", "end_date", "rows", "source_table")
                if k in source
            }
            item["status"] = (
                "LIMITED_EOD_PIT"
                if table == "daily_money_flow" and item["total"]["by_eod"]
                else NA
            )
            daily[table] = item
        minute = minutes(db)
        micro = audit_micro(db)
        extra = supplemental(db)
    return {
        "audit_window": [START, END],
        "timezone": "Asia/Shanghai",
        "development_keys": denominator,
        "keys_total": totals(denominator),
        "snapshot_fingerprint": manifest["fingerprint"],
        "coverage_protocol": "Only keys, source fields and source clocks in development. Outside it only manifests and footer counts. No labels or performance data.",
        "official_client_visible_at": NA,
        "availability_policy": "A source update is a snapshot as-of constraint and not a client timestamp. Require dated availability and local update on the trading day for newly considered end-of-day flows.",
        "baseline_features": list(FIVE_FEATURES),
        "daily": daily,
        "minute": minute,
        "alternative_minute": history_metadata(),
        "microstructure": micro,
        "other": extra,
        "sdk": sdk_scan(),
        "versions": {n: metadata.version(n) for n in ("duckdb", "pyarrow", "zyquant")},
    }


def markdown(report):
    k = report["keys_total"]
    m = report["minute"]
    mt = m["total"]
    alt = report["alternative_minute"]["years"]
    daily = report["daily"]
    q = daily["daily_money_flow"]["total"]
    other = report["other"]
    lines = [
        "# Round 44 数据源与可见时点审计",
        "",
        f"以开发期 2018-01-02 至 2023-12-29 为限，按 Ten 原始候选面板两个键盘点 {k['candidates']:,} 个股票日，覆盖 {k['candidate_days']:,} 个交易日。没有读取收益、标签或预测。开发期以外只统计清单和文件元数据。所有时点按上海时间。",
        "",
        "## 可以使用的范围",
        "",
        f"- 收盘涨停事件的分钟开、高、低、收、量、额可按 T 日 15:00 收盘事件时钟使用。{mt['valid_candidates']:,} 个候选股票日通过连续交易两段各 120 分钟、时点与基础字段校验，共 {mt['candidate_rows']:,} 行。09:30 和 13:00 是分钟起始时刻，末根始于 14:59。不能将首根分钟量充作竞价量。",
        f"- 资金流仅有 {q['by_eod']:,}/{k['candidates']:,} 个键满足 T 日终双时间约束。只允许在收盘后、次日下单前构建，缺失留空。无法覆盖全部六年，不能标作 T 日 15:00 已知。",
        "- 这里的 PIT 以归档的事件时钟和数据源最后更新时刻为准。精确的历史客户端到达时刻没有证据，统一标为 DATA_UNAVAILABLE。后续补抓时间、日历日期和接口名称都不证明当时已经送达。",
        "",
        "## 两类分钟归档",
        "",
        f"两段清单合计 {sum(a['minute_rows'] for a in m['manifest']):,} 行，覆盖 2013-01-04 至 2026-07-24，按当日有交易且收盘价 ≥ 涨停价 − 0.0001 选择。它覆盖收盘涨停事件，不能代表全体股票日。清单内有 {sum(a['approved_close_exception_count'] for a in m['manifest'])} 个已记录的分钟末价与日收盘价差异，不改写原价。候选当日收盘或涨停价有效性仍需逐因子检查。",
        "",
        "| 年份 | 活跃股票日 | 归档事件 | 240 根及字段有效 | 候选键 | 候选有效 | 候选分钟行 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in m["years"]:
        lines.append(
            f"| {r['year']} | {r['market_keys']:,} | {r['events']:,} | {r['valid_events']:,} | {r['candidates']:,} | {r['valid_candidates']:,} | {r['candidate_rows']:,} |"
        )
    lines.extend(
        [
            "",
            f"开发期全归档 {mt['minute_rows']:,} 行、{mt['events']:,} 个股票日，{mt['events'] - mt['valid_events']} 个股票日未通过严格校验。归档与选择清单相差 {m['selection_check']['unmaterialized'] + m['selection_check']['outside_selection']} 键。相较从日线重算的非停牌、有成交、收盘涨停股票日少 {m['selection_check']['missing_close_limit']} 键。候选约 700 万行只对应其交集。",
            "",
            "另一本地按证券归档的分钟库以文件页脚统计。缺少可见时间戳，且 2022 年起截面骤减，不能替换同口径事件归档，标 DATA_UNAVAILABLE。",
            "",
            "| 年份 | 文件数 | 分钟行数 | 含可见时钟的文件 |",
            "|---|---:|---:|---:|",
            *[
                f"| {r['year']} | {r['files']:,} | {r['minute_rows']:,} | {r['files_with_visibility_clock']} |"
                for r in alt
            ],
            "",
            "## 资金流、封单与两融",
            "",
            f"除估值外，快照将可用日期设为交易日与最后更新的上海日期两者中较晚者。日终须同时满足 available_at = T 且 T 00:00 ≤ 本地 source_updated_at < T 次日 00:00。下表另列源端更新在下一交易日 09:25 之前的数量，仅作诊断。开发期最后一天无法在截断内取得下一交易日，次开统计分母为 {k['before_next_open_denominator']:,}。",
            "",
            "| 来源 | 有日期 | 可用日期为 T | 至 T 15:00 | T 日终双锁 | 次日 09:25 前更新 | 扩展使用 |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for table, item in daily.items():
        a = item["total"]
        lines.append(
            f"| {table} | {a['dated']:,} | {a['same_date']:,} | {a['by_close']:,} | {a['by_eod']:,} | {a['by_next_0925']:,} | {item['status']} |"
        )
    lines.extend(
        [
            "",
            "下表同时要求每个字段有限和 turnover_value 为有限正数。大单净流与散户净流已进原始特征，新增只考察超大单减大单、开盘净流、收盘净流，均除以当日成交金额。net_in_open 不代表已经确认的早盘主动买单。",
            "",
            "| 年份 | 候选键 | 日终可用记录 | 超大单与大单差 | 开盘净流 | 收盘净流 |",
            "|---|---:|---:|---:|---:|---:|",
            *[
                f"| {r['year']} | {r['candidates']} | {r['by_eod']} | {r['flow_xl_l_spread']} | {r['flow_open_share']} | {r['flow_close_share']} |"
                for r in daily["daily_money_flow"]["years"]
            ],
            "",
            "2018、2019 无合规资金流，2020、2021 只有部分记录可用。历史修订不倒填，不按全样本均值填补缺口。日内衍生表、融资余额及融券余量、封单金额或其相对流通市值的比例均缺可复用的当日终证据。估值日期本身不证明当时可见，不能绕开分子时点。",
            "",
            f"委托衍生归档有 {report['microstructure']['rows_with_update']:,} 条更新字符串，其中记载日期不晚于信号日的仅 {report['microstructure']['update_date_not_later']:,} 条。h4_volume_order_imbalance、h4_informed_buy_close_ratio、h1_consistent_sell_ratio 等缺独立时点，标 DATA_UNAVAILABLE。现有一致买入、尾 15 分钟量、首末封单变化、收盘封板连续度和尾 30 分钟额等保持冻结，不因本次盘点而获得额外时点背书。",
            "",
            "## 席位、题材和接口",
            "",
            f"本地 AmazingData SDK 版本 {report['sdk']['package']}。以下手册方法和已安装模块名称可交叉核对。日期参数不能证明全历史权限与最早可用日。",
            "",
            "| 手册章节 | 方法 | 手册可查 | 模块可见同名标记 |",
            "|---|---|---|---|",
            *[
                f"| {v['manual_section']} | {key} | {v['documented']} | {v['name_in_installed_query_api']} |"
                for key, v in report["sdk"]["methods"].items()
            ],
            "",
            *summarize_probe(report["sdk"].get("probe")),
            "",
            "- 龙虎榜 get_long_hu_bang 提供交易日、营业部名及买卖金额，手册未给精确披露和送达时刻。审计目录无可验证的席位原始表，游资和机构净买占比标 DATA_UNAVAILABLE。大宗交易与股东户数不能替代。",
            f"- 概念梯队缺具备历史生效与已知日期的题材成分。行业表仅见 {', '.join(other['classifications']['industry_membership'])}，股票池仅见 {', '.join(other['classifications']['universe_membership'])}。申万行业可单独研究，不作概念替代，题材梯队标 DATA_UNAVAILABLE。",
            "- 融资融券 get_margin_detail 的交易日不能证明盘前送达。历史快照 query_snapshot 不能替代逐笔委托或证明在撮合前已经知晓最终结果。严格逐笔委托与盘前确认仍为 DATA_UNAVAILABLE。",
            "",
            "执行 `python -m core.round44.inventory` 可复核本地盘点，指定 `--probe-sdk` 后增加受限的历史抽检。配套 JSON 含年度分母、各字段有限值数和日终合规数、清单指纹、手册指纹与时钟定义。仅统计审计范围内的可用性。",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe-sdk", action="store_true")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        worker(args.worker)
        return
    report = audit()
    if args.probe_sdk:
        check = probe()
        report["sdk"].update(
            probe=check,
            calls=len(check["samples"]),
            historical_entitlement="SAMPLED_ONLY"
            if any(r["status"] == "OK" for r in check["samples"])
            else "UNVERIFIED",
        )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_source_inventory.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    (OUT / "data_source_inventory.md").write_text(markdown(report))


if __name__ == "__main__":
    main()
