"""Private, date-bounded data collection and event projections. No targets are read."""

import argparse
import gzip
import hashlib
import itertools
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SOURCE = "https://datacenter-web.eastmoney.com/api/data/v1/get"
FIRST = pd.Timestamp("2015-01-01")
END = pd.Timestamp("2023-12-29")
DEV = pd.Timestamp("2018-01-02")
KEYS = ["trade_date", "instrument_id"]
SEAT_COLUMNS = (
    "TRADE_DATE,SECUCODE,TRADE_ID,OPERATEDEPT_CODE,OPERATEDEPT_NAME,BUY,SELL,NET"
)
TABLES = {
    "net": (
        "RPT_DAILYBILLBOARD_DETAILSNEW",
        "TRADE_DATE,SECUCODE,TRADE_ID,EXPLANATION,BILLBOARD_NET_AMT,BILLBOARD_BUY_AMT,BILLBOARD_SELL_AMT,ACCUM_AMOUNT",
        "TRADE_DATE,TRADE_ID",
    ),
    "inst": (
        "RPT_ORGANIZATION_TRADE_DETAILS",
        "TRADE_DATE,SECUCODE,EXPLANATION,BUY_AMT,SELL_AMT,NET_BUY_AMT,ACCUM_AMOUNT",
        "TRADE_DATE,SECUCODE,EXPLANATION,NET_BUY_AMT",
    ),
    "buy": (
        "RPT_BILLBOARD_DAILYDETAILSBUY",
        SEAT_COLUMNS,
        "TRADE_DATE,TRADE_ID,BUY,OPERATEDEPT_CODE",
    ),
    "sell": (
        "RPT_BILLBOARD_DAILYDETAILSSELL",
        SEAT_COLUMNS,
        "TRADE_DATE,TRADE_ID,SELL,OPERATEDEPT_CODE",
    ),
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def fetch_page(session, name, year, number, cache):
    require(
        year in range(2015, 2024) and name in TABLES and number >= 1, "Page boundary"
    )
    report, fields, sort = TABLES[name]
    start = f"{year}-01-01"
    stop = min(str(END.date()), f"{year}-12-31")
    params = {
        "reportName": report,
        "columns": fields,
        "filter": f"(TRADE_DATE>='{start}')(TRADE_DATE<='{stop}')",
        "sortColumns": sort,
        "sortTypes": ",".join(["1"] * len(sort.split(","))),
        "pageSize": "500",
        "pageNumber": str(number),
    }
    path = cache / f"{name}_{year}_{number}.json.gz"
    if not path.exists():
        for attempt in range(5):
            try:
                t = time.monotonic()
                response = session.get(
                    SOURCE, params=params, timeout=(5, 20), allow_redirects=False
                )
                response.raise_for_status()
                payload = response.json()
                page = payload.get("result")
                require(
                    page and page.get("data"), "No data: " + str(payload.get("message"))
                )
                rows = page["data"]
                require(
                    all(
                        set(row) == set(fields.split(","))
                        and start <= row["TRADE_DATE"][:10] <= stop
                        for row in rows
                    ),
                    "Unexpected field or date",
                )
                cached = {
                    "params": params,
                    "count": page["count"],
                    "pages": page["pages"],
                    "data": rows,
                }
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(
                    gzip.compress(
                        json.dumps(cached, ensure_ascii=False).encode(), mtime=0
                    )
                )
                tmp.replace(path)
                time.sleep(max(0, 0.65 - (time.monotonic() - t)))
                break
            except Exception as exc:
                print(
                    "retry",
                    name,
                    year,
                    number,
                    type(exc).__name__,
                    str(exc)[:120],
                    flush=True,
                )
                if (
                    getattr(getattr(exc, "response", None), "status_code", None)
                    in (403, 429)
                    or attempt == 4
                ):
                    raise
                time.sleep(2**attempt)
    data = json.loads(gzip.decompress(path.read_bytes()))
    require(data["params"] == params, "Cached query changed")
    return data


def collect_year(job):
    import requests

    name, year, cache = job
    with requests.Session() as session:
        first = fetch_page(session, name, year, 1, cache)
        rows = first["data"].copy()
        for page in range(2, first["pages"] + 1):
            obj = fetch_page(session, name, year, page, cache)
            require(
                first["count"] == obj["count"], "Universe changed during collection"
            )
            rows.extend(obj["data"])
        require(len(rows) == first["count"], "Truncated response")
        path = cache / f"{name}_{year}.parquet"
        pd.DataFrame(rows).to_parquet(path, index=False)
        print(name, year, len(rows), flush=True)


def fetch(cache):
    cache.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(3) as pool:
        jobs = [
            (k, y, cache)
            for k in ("net", "inst", "buy", "sell")
            for y in reversed(range(2015, 2024))
        ]
        list(pool.map(collect_year, jobs))


def official(exchange, day, session):
    date = str(day.date())
    require(FIRST <= day <= END, "Official date")
    if exchange == "XSHG":
        url = "https://query.sse.com.cn/marketdata/tradedata/queryMargin.do"
        params = {
            "isPagination": "true",
            "tabType": "mxtype",
            "detailsDate": date.replace("-", ""),
            "stockCode": "",
            "beginDate": "",
            "endDate": "",
            "pageHelp.pageSize": 5000,
            "pageHelp.pageCount": 50,
            "pageHelp.pageNo": 1,
            "pageHelp.beginPage": 1,
            "pageHelp.cacheSize": 1,
            "pageHelp.endPage": 21,
        }
        ref = "https://www.sse.com.cn/market/othersdata/margin/detail/"
    else:
        url = "https://www.szse.cn/api/report/ShowReport"
        params = {
            "SHOWTYPE": "xlsx",
            "CATALOGID": "1837_xxpl",
            "txtDate": date,
            "tab2PAGENO": 1,
            "TABKEY": "tab2",
        }
        ref = "https://www.szse.cn/disclosure/margin/margin/index.html"
    response = session.get(
        url, params=params, headers={"Referer": ref}, timeout=(6, 18)
    )
    response.raise_for_status()
    return response


def calendar(snapshot):
    files = []
    for y in range(2015, 2024):
        files.extend(
            sorted((snapshot / "trade_calendar" / f"year={y}").rglob("*.parquet"))
        )
    t = pq.read_table(
        files,
        columns=["trade_date", "exchange"],
        filters=[("trade_date", ">=", FIRST.date()), ("trade_date", "<=", END.date())],
        partitioning=None,
        use_threads=False,
    ).to_pandas(use_threads=False)
    a, b = [
        pd.DatetimeIndex(t.loc[t.exchange.eq(ex), "trade_date"]).sort_values()
        for ex in ("XSHG", "XSHE")
    ]
    require(
        a.equals(b) and a.is_unique and a[-1] == END and a[0].year == 2015, "Calendar"
    )
    return a


def official_file(directory, exchange, day):
    ext = "json" if exchange == "XSHG" else "xlsx"
    return directory / f"{exchange}_{day.date()}.{ext}"


def fetch_official(directory, exchange, days):
    import requests

    directory.mkdir(parents=True, exist_ok=True)
    missing = []
    with requests.Session() as session:
        for i, d in enumerate(days):
            path = official_file(directory, exchange, d)
            if path.exists():
                continue
            for attempt in range(4):
                try:
                    t = time.monotonic()
                    r = official(exchange, d, session)
                    if exchange == "XSHG":
                        rows = r.json()["result"]
                        require(
                            rows
                            and all(v["opDate"] == d.strftime("%Y%m%d") for v in rows),
                            "Exchange date",
                        )
                    else:
                        require(r.content[:2] == b"PK", "Invalid XLSX")
                    tmp = path.with_suffix(".partial")
                    tmp.write_bytes(r.content)
                    tmp.replace(path)
                    time.sleep(max(0, 1.01 - (time.monotonic() - t)))
                    break
                except Exception as exc:
                    code = getattr(getattr(exc, "response", None), "status_code", None)
                    print(exchange, d.date(), type(exc).__name__, code, flush=True)
                    if code in (403, 429):
                        raise
                    if attempt == 3:
                        missing.append(str(d.date()))
                    time.sleep(2 ** (attempt + 1))
            if i % 20 == 0:
                print(exchange, i, d.date(), len(missing), flush=True)
    print(exchange, "unavailable", missing, flush=True)


def official_all(directory, snapshot):
    dates = calendar(snapshot)
    start = dates.searchsorted(DEV) - 5
    ordered = dates[start:].append(dates[:start])
    with ThreadPoolExecutor(2) as pool:
        futures = [
            pool.submit(fetch_official, directory, exchange, ordered)
            for exchange in ("XSHG", "XSHE")
        ]
        for job in futures:
            job.result()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def panel_keys(path):
    src = pq.ParquetFile(path)
    idx = src.schema.names.index("trade_date")
    for i in range(src.num_row_groups):
        info = src.metadata.row_group(i).column(idx).statistics
        require(
            info
            and info.has_min_max
            and info.null_count == 0
            and FIRST <= pd.Timestamp(info.min) <= pd.Timestamp(info.max) <= END,
            "Panel cutoff",
        )
    keys = pd.read_parquet(
        path,
        columns=KEYS,
        filters=[("trade_date", ">=", FIRST), ("trade_date", "<=", END)],
    )
    require(
        len(keys) == 77179
        and keys.trade_date.ge(DEV).sum() == 49946
        and not keys.duplicated().any()
        and not keys.isna().any().any(),
        "Frozen key coverage",
    )
    return keys.sort_values(KEYS, ignore_index=True)


def annual(snapshot, table, year, cols):
    require(2015 <= year <= 2023, "Annual partition")
    files = sorted((snapshot / table / f"year={year}").rglob("*.parquet"))
    frame = pq.read_table(
        files,
        columns=KEYS + cols,
        partitioning=None,
        use_threads=False,
        filters=[("trade_date", ">=", FIRST.date()), ("trade_date", "<=", END.date())],
    ).to_pandas(use_threads=False)
    frame["trade_date"] = pd.to_datetime(frame.trade_date).astype("datetime64[ns]")
    require(
        frame.trade_date.dt.year.eq(year).all() and not frame.duplicated(KEYS).any(),
        "Invalid local daily table",
    )
    return frame


def exchange_rows(raw, exchange, day):
    """Fail closed on unknown layouts, mixed dates or truncated downloads."""
    if exchange == "XSHG":
        page = json.loads(raw)
        data = page["result"]
        require(
            data
            and len(data) == int(page["pageHelp"]["total"])
            and all(v["opDate"] == day.strftime("%Y%m%d") for v in data),
            "SSE date or count",
        )
        return [
            (v["stockCode"] + ".XSHG", v["rzye"], v["rzmre"], v["rzche"]) for v in data
        ]
    # The historical SZSE workbook uses inline strings. Only codes and C/D are needed.
    import io
    import re
    from zipfile import ZipFile

    with ZipFile(io.BytesIO(raw)) as book:
        text = book.read("xl/worksheets/sheet1.xml").decode()
    rows = re.findall(r"<row[^>]*>(.*?)</row>", text, re.DOTALL)
    header = re.findall("<t>([^<]+)</t>", rows[0])
    require(
        header[:4] == ["证券代码", "证券简称", "融资买入额(元)", "融资余额(元)"],
        "SZSE header",
    )
    result = []
    pattern = re.compile(r'<c r="([ACD])\d+"[^>]*><is><t>([^<]*)</t>')
    for row in rows[1:]:
        cells = dict(pattern.findall(row))
        require(
            len(cells) == 3 and cells["A"].isdigit() and len(cells["A"]) == 6,
            "SZSE layout",
        )
        bal, amt = (
            float(cells[k].replace(",", ""))
            if cells[k] not in ("", "-", "--")
            else np.nan
            for k in ("D", "C")
        )
        result.append((cells["A"] + ".XSHE", bal, amt, np.nan))
    require(len(result) > 0, "Empty SZSE bulletin")
    return result


def statements(folder, days, exchange):
    records = []
    source = hashlib.sha256()
    missing = []
    for d in days:
        require(FIRST <= d <= END, "Official clock")
        path = official_file(folder, exchange, d)
        if not path.exists():
            missing.append(str(d.date()))
            continue
        raw = path.read_bytes()
        source.update(path.name.encode() + hashlib.sha256(raw).digest())
        records.extend((d, *row) for row in exchange_rows(raw, exchange, d))
    columns = KEYS + ["balance", "buy", "repay"]
    x = pd.DataFrame(records, columns=columns)
    x["trade_date"] = pd.to_datetime(x.trade_date)
    for k in columns[2:]:
        x[k] = pd.to_numeric(x[k], errors="raise")
        require(x[k].dropna().ge(0).all(), "Negative exchange amount")
    require(not x.duplicated(KEYS).any(), "Duplicate exchange record")
    return x, {
        "days": len(days) - len(missing),
        "missing": missing,
        "rows": len(x),
        "sha256": source.hexdigest(),
    }


def agreement(a, b):
    """One-cent tolerance, no relative tolerance even for very large balances."""
    return a.sub(b).abs().le(0.010001)


def audit_exchange(x, h, exchange):
    h = h[h.instrument_id.str.endswith(exchange)]
    # Score only delivered dates. Unexpected extra securities, including ETFs, are counted separately.
    h = h[h.trade_date.isin(x.trade_date)]
    z = x.merge(h, on=KEYS, how="outer", indicator=True, validate="1:1")
    present = z._merge.eq("both")
    out = {
        "public_only": int(z._merge.eq("left_only").sum()),
        "local_only": int(z._merge.eq("right_only").sum()),
        "matched": int(present.sum()),
    }
    for a, b in (
        ("balance", "financing_balance"),
        ("buy", "financing_buy_value"),
        ("repay", "financing_repayment_value"),
    ):
        if exchange == "XSHE" and a == "repay":
            continue
        diff = z.loc[present, a].sub(z.loc[present, b]).abs()
        out[a] = {
            "within_cent": int(diff.le(0.010001).sum()),
            "differ": int(diff.gt(0.010001).sum()),
            "missing_pair": int(diff.isna().sum()),
            "max_abs_diff": float(diff.max()) if diff.count() else None,
        }
    # SZSE's workbook has no date column. Require date-specific independent agreement.
    if exchange == "XSHE" and not x.empty:
        aligned = agreement(z.balance, z.financing_balance) & agreement(
            z.buy, z.financing_buy_value
        )
        corroborated = set(z.loc[aligned & (z.buy > 0), "trade_date"])
        require(
            set(x.trade_date).issubset(corroborated), "Uncorroborated SZSE file date"
        )
    return out


def derive_margin(events):
    """Repayments are observed amounts. No inferred flow is substituted for missing records."""
    x = events.copy()
    sh = x.instrument_id.str.endswith(".XSHG")
    corroborated = (
        agreement(x.balance, x.financing_balance)
        & agreement(x.buy, x.financing_buy_value)
        & agreement(x.buy - x.financing_repayment_value, x.balance - x.prior_balance)
    )
    direct = x.buy - x.repay
    checked = x.buy - x.financing_repayment_value
    # Do not backfill missing repayments with balance changes. An observed
    # SSE disclosure is retained only when reproducible from public balances.
    reconciled = agreement(direct, x.balance - x.prior_balance)
    x["margin_net_buy_ratio"] = direct.where(sh & reconciled) / x.amount
    x["sz_checked_net_diagnostic"] = checked.where(~sh & corroborated) / x.amount
    x["sse_direct_net_diagnostic"] = direct.where(sh) / x.amount
    x["margin_bal_chg_5d"] = x.balance / x.five_back.where(x.five_back > 0) - 1
    x["local_net"] = (x.financing_buy_value - x.financing_repayment_value) / x.amount
    x["local_change"] = (
        x.financing_balance / x.local_five_back.where(x.local_five_back > 0) - 1
    )
    return x


def eligible_clock(x):
    update = (
        pd.to_datetime(x.source_updated_at, utc=True)
        .dt.tz_convert("Asia/Shanghai")
        .dt.tz_localize(None)
    )
    delay = pd.to_datetime(x.available_at)
    return delay.le(x.next_session) & (
        update < x.next_session + pd.Timedelta(hours=9, minutes=15)
    )


def shift_to_event(z, dates, k, old, new):
    src = z[KEYS + [old]].rename(columns={old: new}).copy()
    src["trade_date"] = src.trade_date.map(dict(zip(dates[:-k], dates[k:])))
    return src.dropna(subset=["trade_date"])


def daily(snapshot, exchange_dir, events, dates, wait_seconds=0):
    audits = {}
    local = []
    public = []
    sessions = []
    timeout = time.monotonic() + wait_seconds
    # The downloader starts with the development dates. Consume each closed
    # year once, then sort back into signal order before calculating any lags.
    relevant = [events[KEYS]]
    for lag in (1, 5):
        part = events[KEYS].copy()
        part["trade_date"] = part.trade_date.map(dict(zip(dates[lag:], dates[:-lag])))
        relevant.append(part.dropna())
    needed = pd.concat(relevant, ignore_index=True).drop_duplicates()
    for year in [*range(2018, 2024), *range(2015, 2018)]:
        d = dates[dates.year == year]
        while not all(
            official_file(exchange_dir, ex, t).is_file()
            for ex in ("XSHG", "XSHE")
            for t in d
        ):
            require(time.monotonic() < timeout, f"Missing exchange files for {year}")
            time.sleep(8)
        group = events.loc[events.trade_date.dt.year.eq(year)]
        query = needed.loc[needed.trade_date.dt.year.eq(year)]
        h = annual(
            snapshot,
            "daily_margin",
            year,
            [
                "financing_balance",
                "financing_buy_value",
                "financing_repayment_value",
                "available_at",
                "source_updated_at",
            ],
        )
        amount = annual(snapshot, "daily_raw", year, ["amount"])
        sessions.append(group.merge(amount, on=KEYS, how="left", validate="1:1"))
        local.append(query.merge(h, on=KEYS, validate="1:1"))
        audits[str(year)] = {}
        for exchange in ("XSHG", "XSHE"):
            f, counts = statements(exchange_dir, d, exchange)
            counts["comparison"] = audit_exchange(f, h, exchange)
            audits[str(year)][exchange] = counts
            public.append(query.merge(f, on=KEYS, validate="1:1"))
        print("Reconciled", year, flush=True)
    q = pd.concat(sessions, ignore_index=True).sort_values(KEYS, ignore_index=True)
    require((q.amount > 0).all() and q[KEYS].equals(events), "Daily amount")
    h = pd.concat(local, ignore_index=True)
    f = pd.concat(public, ignore_index=True)
    q = q.merge(h, on=KEYS, how="left", validate="1:1").merge(
        f, on=KEYS, how="left", validate="1:1"
    )
    for z, lag, source, name in [
        (f, 1, "balance", "prior_balance"),
        (f, 5, "balance", "five_back"),
        (h, 5, "financing_balance", "local_five_back"),
    ]:
        q = q.merge(
            shift_to_event(z, dates, lag, source, name),
            on=KEYS,
            how="left",
            validate="1:1",
        )
    q["next_session"] = q.trade_date.map(dict(itertools.pairwise(dates)))
    require(q.next_session.notna().all(), "Entry clock")
    q = derive_margin(q)
    q["pre0915"] = eligible_clock(q)
    audit_events = []
    for (y, ex), s in q.groupby([q.trade_date.dt.year, q.instrument_id.str[-4:]]):
        tax = s.financing_balance.notna()
        raw = s.balance.notna()
        same = (
            raw
            & tax
            & agreement(s.balance, s.financing_balance)
            & agreement(s.buy, s.financing_buy_value)
        )
        repayment = s.repay if ex == "XSHG" else s.financing_repayment_value.where(same)
        complete = (
            s.prior_balance.notna()
            & s.balance.notna()
            & s.buy.notna()
            & repayment.notna()
        )
        concordant = agreement(s.buy - repayment, s.balance - s.prior_balance)
        audit_events.append(
            {
                "year": int(y),
                "exchange": ex,
                "signals": len(s),
                "local_matches": int(tax.sum()),
                "public_matches": int(raw.sum()),
                "public_local_same": int(same.sum()),
                "local_available_and_updated_by_0915": int((s.pre0915 & tax).sum()),
                "friday_pre0915": int(
                    (s.pre0915 & tax & s.trade_date.dt.weekday.eq(4)).sum()
                ),
                "official_direct_repayment": int(s.repay.count()),
                "official_preceding_balance_missing": int(
                    (raw & s.prior_balance.isna()).sum()
                ),
                "official_confirmed_net": int(s.margin_net_buy_ratio.count()),
                "official_five_day_change": int(s.margin_bal_chg_5d.count()),
                "sz_diagnostic_matches": int(s.sz_checked_net_diagnostic.count()),
                "published_balance_flow_agree": int((complete & concordant).sum()),
                "published_balance_flow_disagree": int((complete & ~concordant).sum()),
                "flow_incomplete": int((raw & ~complete).sum()),
                "local_net_nonmissing": int(s.local_net.count()),
                "local_change_nonmissing": int(s.local_change.count()),
            }
        )
    return q, {"official": audits, "event_clock": audit_events}


LH = ["lhb_net_buy_ratio", "lhb_inst_net_ratio", "lhb_buy1_conc"]
REFERENCE = "lhb_lhasa_net_ratio"
MARGIN = ["margin_net_buy_ratio", "margin_bal_chg_5d"]
FACTOR_NAMES = LH + MARGIN


def read_report(cache, table, year):
    require(year in range(2015, 2024), "Report clock")
    x = pd.read_parquet(
        cache / f"{table}_{year}.parquet",
        columns=TABLES[table][1].split(","),
        filters=[
            ("TRADE_DATE", ">=", f"{year}-01-01"),
            ("TRADE_DATE", "<=", min(f"{year}-12-31 23:59:59", "2023-12-29 23:59:59")),
        ],
    )
    require(
        len(x) > 0 and pd.to_datetime(x.TRADE_DATE).between(FIRST, END).all(),
        "Report date",
    )
    if "TRADE_ID" in x:
        x["TRADE_ID"] = pd.to_numeric(x.TRADE_ID, errors="raise").astype(int)
    return x


def daily_reasons(x):
    reason = x.EXPLANATION.fillna("")
    # A multi-day abnormal-move list is not a one-session flow.
    return reason.str.contains(
        "日涨|日跌|日收盘|日价格|日振幅|日换手"
    ) & ~reason.str.contains("连续|累计|异常期间|融资|融券")


def top5_ratios(seats):
    groups = seats.groupby("TRADE_ID").BUY
    sums = groups.sum()
    return groups.max().div(sums.where(sums > 0)).where(groups.count() == 5)


def summarize_seats(x, buy, sell):
    # Quotes for a seat on both sides can repeat in both reports. Match by
    # reported department identity AND flows. Anonymous institutions may be distinct.
    for frame in (buy, sell):
        require(
            frame.groupby("TRADE_ID").size().le(5).all(),
            "More than five reported seats",
        )
    x = x.copy()
    x["lhb_buy1_conc"] = x.TRADE_ID.map(top5_ratios(buy))
    merged = pd.concat([buy, sell], ignore_index=True)
    complete = buy.groupby("TRADE_ID").BUY.count().eq(5) & sell.groupby(
        "TRADE_ID"
    ).SELL.count().eq(5)
    names = merged.OPERATEDEPT_NAME.fillna("")
    inst = names.str.contains("机构专用")
    no_inst = ~inst.groupby(merged.TRADE_ID).any()
    names_known = names.ne("").groupby(merged.TRADE_ID).all()
    # A zero is defensible only for a fully disclosed list with no matching name.
    known = complete & names_known
    lack = x.NET_BUY_AMT.isna() & x.TRADE_ID.isin(known[known & no_inst].index)
    x.loc[lack, "NET_BUY_AMT"] = 0.0
    x["inst_zero_from_complete_list"] = lack
    # Reference only. Membership here is literal, not a proprietary seat classification.
    ls = merged[names.str.contains("拉萨")].drop_duplicates(
        ["TRADE_ID", "OPERATEDEPT_NAME", "BUY", "SELL", "NET"]
    )
    ls_value = ls.groupby("TRADE_ID").NET.sum(min_count=1)
    no_ls = ~names.str.contains("拉萨").groupby(merged.TRADE_ID).any()
    raw = x.TRADE_ID.map(ls_value)
    raw = raw.mask(x.TRADE_ID.isin(no_ls[no_ls].index), 0.0)
    x["lhasa_net"] = raw.where(x.TRADE_ID.isin(known[known].index))
    return x


def billboard(rows, net, inst, buy, sell):
    match = ["TRADE_DATE", "SECUCODE", "EXPLANATION"]
    require(
        net.TRADE_ID.is_unique
        and not net.duplicated(match).any()
        and not inst.duplicated(match).any(),
        "Ambiguous report",
    )
    n = net[daily_reasons(net)].copy()
    n["trade_date"] = pd.to_datetime(n.TRADE_DATE).astype("datetime64[ns]")
    n["instrument_id"] = n.SECUCODE.str.replace(
        ".SH", ".XSHG", regex=False
    ).str.replace(".SZ", ".XSHE", regex=False)
    n = rows[KEYS + ["amount"]].merge(n, on=KEYS, validate="1:m")
    n = n.merge(
        inst[match + ["NET_BUY_AMT", "BUY_AMT", "SELL_AMT"]],
        on=match,
        how="left",
        validate="1:1",
    )
    n["reported_inst"] = n.NET_BUY_AMT.notna()
    require(
        agreement(
            n.BILLBOARD_NET_AMT, n.BILLBOARD_BUY_AMT - n.BILLBOARD_SELL_AMT
        ).all(),
        "Inconsistent aggregate net",
    )
    require(
        (~n.reported_inst | agreement(n.NET_BUY_AMT, n.BUY_AMT - n.SELL_AMT)).all(),
        "Inconsistent institutional net",
    )
    detail = [
        n[match[:2] + ["TRADE_ID"]].merge(
            side, on=match[:2] + ["TRADE_ID"], validate="1:m"
        )
        for side in (buy, sell)
    ]
    n = summarize_seats(n, *detail)
    n["lhb_net_buy_ratio"] = n.BILLBOARD_NET_AMT / n.amount
    n["lhb_inst_net_ratio"] = n.NET_BUY_AMT / n.amount
    n["lhb_lhasa_net_ratio"] = n.lhasa_net / n.amount
    groups = n.groupby(KEYS, sort=False)
    # Different reasons may describe the same day. Collapse agreement only, never sum reasons.
    names = [*LH, REFERENCE]
    conflicts = groups[names].nunique().gt(1)
    facts = groups[names].first().mask(conflicts).reset_index()
    single = n.drop_duplicates(KEYS)
    audit = {
        "source_counts": {
            "net": len(net),
            "institution": len(inst),
            "buy": len(buy),
            "sell": len(sell),
        },
        "source_daily_matches": len(n),
        "matched_keys": len(facts),
        "repeated_reasons": len(n) - len(facts),
        "institution_reported": int(single.reported_inst.sum()),
        "institution_zero_by_verified_absence": int(
            single.inst_zero_from_complete_list.sum()
        ),
        "turnover_disagreement_gt_1pct": int(
            (single.ACCUM_AMOUNT.div(single.amount).sub(1).abs() > 0.01).sum()
        ),
        "conflicts": {k: int(conflicts[k].sum()) for k in names},
    }
    return facts, audit


def all_lhb(cache, events):
    rows = []
    stats = {}
    for y, group in events.groupby(events.trade_date.dt.year):
        by_year, audit = billboard(
            group, *(read_report(cache, k, y) for k in ("net", "inst", "buy", "sell"))
        )
        audit["source_hashes"] = {k: digest(cache / f"{k}_{y}.parquet") for k in TABLES}
        rows.append(by_year)
        stats[str(y)] = audit
    lhb = events[KEYS].merge(
        pd.concat(rows, ignore_index=True), on=KEYS, how="left", validate="1:1"
    )
    require(
        lhb.lhb_buy1_conc.dropna().between(0.2 - 1e-12, 1).all(),
        "Top-five share bounds",
    )
    return lhb, stats


def spot_disclosures(folder):
    """Independent calendar samples. No event IDs or private inputs leave the machine."""
    import re
    from urllib.parse import parse_qs, urlsplit

    import requests

    folder.mkdir(parents=True, exist_ok=True)
    dates = (
        "2018-06-15",
        "2019-06-17",
        "2020-06-15",
        "2021-06-15",
        "2022-06-15",
        "2023-06-15",
    )
    for day in dates:
        assert FIRST <= pd.Timestamp(day) <= END
        sse = folder / f"SSE_{day}.json"
        sz = folder / f"SZSE_{day}.json"
        if not sse.exists():
            params = {
                "isPagination": "true",
                "pageHelp.pageSize": 2000,
                "pageHelp.pageNo": 1,
                "pageHelp.beginPage": 1,
                "pageHelp.endPage": 1,
                "pageHelp.cacheSize": 1,
                "sqlId": "JYGKXX_XQ",
                "tradeDateStart": day,
                "tradeDateEnd": day,
                "branchName": "",
                "secCode": "",
                "refType": "",
                "bsType": "",
                "jsonCallBack": "callback",
            }
            r = requests.get(
                "https://query.sse.com.cn/commonSoaQuery.do",
                params=params,
                timeout=15,
                headers={
                    "Referer": "https://www.sse.com.cn/disclosure/diclosure/public/inquirydata/index.shtml"
                },
            )
            r.raise_for_status()
            obj = json.loads(r.text[r.text.index("{") : r.text.rindex("}") + 1])
            rows = obj["result"]
            require(
                len(rows) == int(obj["pageHelp"]["total"])
                and all(v["tradeDate"] == day.replace("-", "") for v in rows),
                "Unexpected SSE date",
            )
            sse.write_text(json.dumps(rows, ensure_ascii=False))
            print(day, len(rows), flush=True)
            time.sleep(2)
        if sz.exists():
            continue
        # Use only the public list's first single-session record, in source order.
        root = "https://www.szse.cn/api/report/ShowReport/data"
        params = {
            "SHOWTYPE": "JSON",
            "CATALOGID": "1842_xxpl_after",
            "txtStart": day,
            "txtEnd": day,
            "tab1PAGENO": 1,
            "TABKEY": "tab1",
        }
        hdr = {"Referer": "https://www.szse.cn/disclosure/deal/public/index.html"}
        response = requests.get(root, params=params, headers=hdr, timeout=15)
        response.raise_for_status()
        rows = response.json()[0]["data"]
        require(rows and all(v["dqrq"] == day for v in rows), "Unexpected SZSE date")
        selected = next(
            v
            for v in rows
            if re.search("日价格|日涨幅|日收盘|日振幅|日换手", v["plyy"])
            and not re.search("连续|累计|异常期间", v["plyy"])
        )
        query = parse_qs(
            urlsplit(re.search(r"a-param='([^']+)'", selected["bz"])[1]).query
        )
        require(
            query.get("DQRQ") == [day]
            and query.get("CATALOGID") == ["1842_detal"]
            and query.get("ZQDM") == [selected["zqdm"]],
            "Unrecognized public detail",
        )
        time.sleep(2)
        params = {
            "SHOWTYPE": "JSON",
            "CATALOGID": "1842_detal",
            "TABKEY": "tab1,tab2",
            "DQRQ": day,
            "ZQDM": selected["zqdm"],
            "ZBDM": query["ZBDM"][0],
        }
        detail = requests.get(root, params=params, headers=hdr, timeout=15)
        detail.raise_for_status()
        sections = [block["data"] for block in detail.json()]
        require(len(sections) == 2, "Unexpected detail count")
        sz.write_text(
            json.dumps(
                {
                    "date": day,
                    "code": selected["zqdm"],
                    "reason": selected["plyy"],
                    "sides": sections,
                },
                ensure_ascii=False,
            )
        )
        print(day, [len(x) for x in sections], flush=True)
        time.sleep(2)


def spot_check(folder, cache):
    """Cross-check terminal-independent annual samples against the two exchange websites."""
    counts = {}
    for y in range(2018, 2024):
        day = f"{y}-06-17" if y == 2019 else f"{y}-06-15"
        sh = pd.DataFrame(json.loads((folder / f"SSE_{day}.json").read_bytes()))
        require(sh.tradeDate.eq(day.replace("-", "")).all(), "Sample clock")
        sh = sh[
            sh.secType.eq("A")
            & sh.refType.isin(["11", "12", "13", "14"])
            & sh.abnormalStart.eq(sh.abnormalEnd)
        ]
        sz = json.loads((folder / f"SZSE_{day}.json").read_bytes())
        require(sz["date"] == day and sz["sides"][0][0]["dqrq"] == day, "Sample clock")
        net = read_report(cache, "net", y)
        pick = net[daily_reasons(net) & net.TRADE_DATE.str.startswith(day)]
        reports = {}
        for direction, field in (("buy", "BUY"), ("sell", "SELL")):
            frame = read_report(cache, direction, y)
            reports[direction] = (
                frame[frame.TRADE_ID.isin(pick.TRADE_ID)]
                .groupby("SECUCODE")[field]
                .apply(lambda z: np.sort(z.dropna().to_numpy()))
            )
        checks = {"day": day}
        for ex, side, tol in (("XSHG", sh, 0.010001), ("XSHE", sz, 1.000001)):
            groups = (
                side.groupby("secCode")
                if ex == "XSHG"
                else [(side["code"], pd.DataFrame(side["sides"][1]))]
            )
            total = available = equal = 0
            observed_max = 0.0
            length_mismatch = 0
            for code, items in groups:
                ticker = code + (".SH" if ex == "XSHG" else ".SZ")
                ok = matched = True
                for direction, tag, zh, amount in (
                    ("buy", "B", "买", "mrje"),
                    ("sell", "S", "卖", "mcje"),
                ):
                    if ticker not in reports[direction]:
                        matched = False
                        break
                    if ex == "XSHG":
                        official = (
                            items.loc[items.bsType.eq(tag), "branchTxAmt"]
                            .astype(float)
                            .to_numpy()
                        )
                    else:
                        official = (
                            items.loc[items.mmlb.str.startswith(zh), amount]
                            .str.replace(",", "", regex=False)
                            .astype(float)
                            .to_numpy()
                        )
                    observed = reports[direction].loc[ticker]
                    if len(observed) != len(official):
                        length_mismatch += 1
                        ok = False
                    elif len(observed):
                        error = float(np.max(np.abs(observed - np.sort(official))))
                        observed_max = max(observed_max, error)
                        ok &= error <= tol
                total += 1
                available += int(matched)
                equal += int(matched and ok)
            checks[ex] = {
                "symbols": total,
                "available": available,
                "within_tolerance": equal,
                "different_lengths": length_mismatch,
                "max_error_yuan": round(observed_max, 4),
                "amount_tolerance_yuan": round(tol, 2),
            }
        counts[str(y)] = checks
    return counts


def make_report(events, margin, lhb, spot):
    dev = events[events.trade_date >= DEV]
    evidence = pd.DataFrame(margin["event_clock"])
    subset = evidence[evidence.year.ge(2018)]
    check_stats = {
        key: int(subset[key].sum()) for key in subset if key not in ("year", "exchange")
    }
    require(
        dev.margin_net_buy_ratio.dropna()
        .index.isin(dev.index[dev.instrument_id.str.endswith(".XSHG")])
        .all(),
        "Unverified repayments",
    )
    verified = {k: False for k in LH}
    verified.update({k: bool(dev[k].notna().any()) for k in MARGIN})
    totals = {}
    for ex in ("XSHG", "XSHE"):
        counts = [margin["official"][str(y)][ex] for y in range(2015, 2024)]
        totals[ex] = {k: sum(x[k] for x in counts) for k in ("days", "rows")}
        for k in ("matched", "public_only", "local_only"):
            totals[ex][k] = sum(x["comparison"][k] for x in counts)
        for name in ("balance", "buy", "repay"):
            amounts = [x["comparison"][name] for x in counts if name in x["comparison"]]
            if amounts:
                totals[ex][name] = {
                    k: sum(z[k] for z in amounts)
                    for k in ("within_cent", "differ", "missing_pair")
                }
                totals[ex][name]["max_abs_diff"] = max(
                    z["max_abs_diff"] or 0 for z in amounts
                )
    return {
        "rows": len(events),
        "development_rows": len(dev),
        "from": str(events.trade_date.min().date()),
        "until": str(events.trade_date.max().date()),
        "clock": "2015–2017 warm-up. 2018–2023 development. Latest exchange session 2023-12-29.",
        "verified": verified,
        "verification_definition": "True denotes a rule-based reconstruction from public exchange bulletins with the stated checks. It does not establish a timestamped original vintage or actual broker delivery.",
        "first_release_verified": {k: False for k in FACTOR_NAMES},
        "verified_before_0915": {k: False for k in FACTOR_NAMES},
        "margin_time": "Both exchanges prescribe pre-open disclosure. These downloads have no immutable record of the original minute or revisions. A venue disclosure rule is not evidence of receipt before the 09:15 call auction.",
        "margin_revision": "Shanghai uses the last submission by 22:00 for public figures. Shenzhen specifies regulatory-only corrections, with ordinary or emergency submissions used for disclosure. A vendor update timestamp may reflect late loading. We cannot rule out later changes to the historical download itself.",
        "source_clock": "Local availability day no later than T+1 and UTC update converted to Asia/Shanghai strictly earlier than T+1 09:15. Clock check only. Not used for selection.",
        "margin_net_buy_ratio": "Shanghai only. Published financing purchases minus published repayments, divided by local T-day turnover. Retain only if also equal to the change in published financing balance from T-1 to T within one cent. Never infer an unobserved repayment.",
        "margin_bal_chg_5d": "Both exchanges. Published balance at T divided by positive published balance five exchange sessions earlier, minus one. Missing on either end remains missing.",
        "shenzhen": "No repayment column in the public XLSX. File date from the request is corroborated by same-day local buy amount and balance. Local repayments are excluded from confirmed flows. The separate diagnostic requires agreement of buy, balance, and adjacent balance change.",
        "lhb_net_buy_ratio": "One-day reported net buy / local T-day turnover. Multiple equivalent reasons count once. Multi-session and financing-only bulletins excluded.",
        "lhb_inst_net_ratio": "One-day reported institutional net buy / local T-day turnover. Zero only when both five-seat lists are complete and identify no institutional seat or when the source reports zero.",
        "lhb_buy1_conc": "Largest buy-side amount divided by the sum of all five buy-side amounts. Missing on incomplete lists.",
        "lhb_lhasa_net_ratio": "Reference only. Net of disclosed seats with 拉萨 in the department name over T turnover. Exact mirrored entries counted once. No inference about investor identity.",
        "lhb_time": "The historical vendor reports carry trade dates, not verifiable publication or revision times. Only same-day variables were requested for archived pages. All three columns are time-assumption diagnostics, never validation inputs.",
        "lhb_spot_method": "June 15, or the next weekday, each development year. All Shanghai main-board daily A-share reason codes 11-14, plus the first single-session stock on the first Shenzhen public results page. Compare the ordered buy and sell amounts independently. No model output or event key was used in sample selection.",
        "missing": "Non-disclosures and missing instrument dates are not filled. Repeat reasons with conflicting values are excluded by field. Reference and sensitivity data are not eligible factors.",
        "source_urls": {
            "exchange_rules_sse": "https://www.sse.com.cn/services/tradingservice/margin/rules/c/c_20150912_3987306.shtml",
            "sse_reporting": "https://www.sse.com.cn/lawandrules/guide2025/stock/jyglywznylc/zn/c/c_20230404_10797853.shtml",
            "exchange_rules_szse": "https://investor.szse.cn/knowledge/stock/margin/t20190724_568897.html",
            "szse_reporting": "https://docs.static.szse.cn/www/lawrules/service/member/W020230901534859402978.pdf#page=17",
            "sse_margin": "https://www.sse.com.cn/market/othersdata/margin/detail/",
            "szse_margin": "https://www.szse.cn/disclosure/margin/margin/index.html",
            "sse_seats": "https://www.sse.com.cn/disclosure/diclosure/public/inquirydata/index.shtml",
            "szse_seats": "https://www.szse.cn/disclosure/deal/public/index.html",
            "billboard": SOURCE,
        },
        "reports": {k: v[0] for k, v in TABLES.items()},
        "turnover_check": "Denominator is always the same local daily_raw.amount (CNY). Counts of vendor turnover differences greater than 1% are diagnostic only.",
        "development_clock_counts": check_stats,
        "official_comparison": totals,
        "coverage": {
            k: {"valid": int(dev[k].count()), "rate": float(dev[k].notna().mean())}
            for k in [*FACTOR_NAMES, REFERENCE]
        },
        "annual_coverage": {
            str(year): {
                "rows": len(block),
                **{k: int(block[k].count()) for k in [*FACTOR_NAMES, REFERENCE]},
            }
            for year, block in events.groupby(events.trade_date.dt.year)
        },
        "lhb_by_year": lhb,
        "exchange_spot_checks": spot,
        **margin,
    }


def run(base, snapshot, sources, out, download=False, wait_seconds=0):
    out.mkdir(parents=True, exist_ok=True)
    dates = calendar(snapshot)
    keys = panel_keys(base)
    cache = sources / "cache"
    exchange_dir = sources / "exchange"
    samples = sources / "sample"
    if download:
        fetch(cache)
        spot_disclosures(samples)
        official_all(exchange_dir, snapshot)
    daily_rows, margin = daily(snapshot, exchange_dir, keys, dates, wait_seconds)
    lhb, stats = all_lhb(cache, daily_rows)
    spot = spot_check(samples, cache)
    events = daily_rows[KEYS + MARGIN].merge(lhb, on=KEYS, validate="1:1")[
        KEYS + FACTOR_NAMES + [REFERENCE]
    ]
    require(
        events[KEYS].equals(keys)
        and not np.isinf(events[FACTOR_NAMES + [REFERENCE]]).any().any(),
        "Output alignment",
    )
    report = make_report(events, margin, stats, spot)
    file = out / "alt51.parquet"
    extras = out / "alt51_sensitivity.parquet"
    daily_rows[
        KEYS
        + [
            "sse_direct_net_diagnostic",
            "sz_checked_net_diagnostic",
            "local_net",
            "local_change",
        ]
    ].to_parquet(extras, index=False)
    events.to_parquet(file, index=False)
    pd.testing.assert_frame_equal(
        pd.read_parquet(
            file, filters=[("trade_date", ">=", FIRST), ("trade_date", "<=", END)]
        ),
        events,
        check_exact=True,
    )
    report.update(
        {
            "base_sha256": digest(base),
            "sha256": digest(file),
            "sensitivity_sha256": digest(extras),
        }
    )
    (out / "alt51_audit.json").write_text(
        json.dumps(
            report, allow_nan=False, indent=2, sort_keys=True, ensure_ascii=False
        )
        + "\n"
    )
    print(
        report["development_clock_counts"],
        report["coverage"],
        report["verified"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "snapshot", "sources", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Obtain missing public reports before local processing.",
    )
    parser.add_argument(
        "--wait-seconds",
        type=int,
        default=0,
        help="Wait for an active local exchange download.",
    )
    run(**vars(parser.parse_args()))
