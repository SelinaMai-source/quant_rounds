"""Point-in-time order-size and minute participation features. No target or score input."""

import os
import hashlib
import json
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
TOP = Path(os.environ["TOP"]).resolve()
KEYS = ["trade_date", "instrument_id"]
START = "2015-01-05"
END = "2023-12-29"
BASE = (
    TOP / "research/round49_additive_core_expansion/result/round49/private/base.parquet"
)
MINUTE = ["liq_burst_bias", "liq_down_absorb", "liq_close_pressure"]
FUND = ["flow_opposed_p5", "flow_absorb_p10", "flow_block_surprise_t"]
COLUMNS = MINUTE + FUND
DEFINITIONS = {
    MINUTE[0]: (
        "放量方向偏差",
        "sum(a² s)/sum(a²) − sum(a s)/sum(a)",
        "放大高成交额分钟的权重，衡量大额成交时段相对平时偏向上涨还是下跌。",
    ),
    MINUTE[1]: (
        "下跌成交吸收差",
        "sum(a 1[d<0])/sum(a 1[d!=0]) − sum(max(-d,0))/sum(abs(d))",
        "下跌分钟消耗的成交额份额超过价格下行份额时，下行单位位移需要更多成交。",
    ),
    MINUTE[2]: (
        "分钟收盘位置压力",
        "sum(a (2C−H−L)/(H−L))/sum(a), H>L",
        "比较有波动的成交分钟里，收盘价靠近当分钟高点还是低点。",
    ),
    FUND[0]: (
        "五日主散对立",
        "sum(sign(B) min(abs(B),abs(S)) 1[B*S<0])/sum(A), T−5..T−1",
        "仅累计大额净买与小额净卖或其反向对立中相互匹配的部分。",
    ),
    FUND[1]: (
        "十日下跌日吸筹",
        "sum(B 1[close<pre_close])/sum(A 1[close<pre_close]), T−10..T−1",
        "用下跌日实际成交额归一化这些交易日的大额净流入。",
    ),
    FUND[2]: (
        "大额参与度异常",
        "G_T/U_T − sum(G)/sum(U), T−5..T−1",
        "当日大额资金双边参与比例相对过去五日的变化。",
    ),
}


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def sha(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def event_keys(path):
    pf = pq.ParquetFile(path)
    idx = pf.schema.names.index("trade_date")
    for i in range(pf.num_row_groups):
        stats = pf.metadata.row_group(i).column(idx).statistics
        require(
            stats
            and stats.has_min_max
            and not stats.null_count
            and pd.Timestamp(START)
            <= pd.Timestamp(stats.min)
            <= pd.Timestamp(stats.max)
            <= pd.Timestamp(END),
            "Development keys outside bounds",
        )
    keys = pd.read_parquet(path, columns=KEYS)
    require(
        len(keys) == 77179 and keys.trade_date.max() == pd.Timestamp("2023-12-28"),
        "Cohort mismatch",
    )
    return keys


def minute_summary(db):
    """Reduce endpoint prints into their last session minute, then calculate signed participation."""
    return db.sql("""
    WITH source AS (
        SELECT m.trade_date,m.instrument_id,bar_time,m.open,m.high,m.low,m.close,m.volume,m.amount,
            (epoch(bar_time)-epoch(m.trade_date)+28800)/60 AS tick,
            (epoch(event_available_at)-epoch(m.trade_date)+28800)/60 AS seen
        FROM bars m SEMI JOIN events USING(trade_date,instrument_id)
    ), cash AS (
        SELECT trade_date,instrument_id,case when tick in (690,900) then tick-1 else tick end AS slot,
            arg_min(open,bar_time) AS op, arg_max(close,bar_time) AS px,max(high) AS hi,min(low) AS lo,
            sum(volume)::DOUBLE AS vol,sum(amount)::DOUBLE AS a,count(*) AS n,
            bool_and(seen IS NOT NULL AND seen BETWEEN tick AND 900
                     AND (tick BETWEEN 570 AND 690 OR tick BETWEEN 780 AND 900) AND tick=floor(tick)
                     AND coalesce(least(open,close)>0 AND high>=greatest(open,close)
                         AND low>0 AND low<=least(open,close) AND amount>=0 AND volume>=0,false)) AS ok
        FROM source GROUP BY 1,2,3
    ), movement AS (
        SELECT *,px-coalesce(lag(px) OVER (PARTITION BY trade_date,instrument_id ORDER BY slot),op) AS delta
        FROM cash
    )
    SELECT trade_date,instrument_id,count(*) AS slots,sum(n)::INT AS raw_bars,bool_and(ok) AS ok,
        arg_max(px,slot) AS px,sum(a) AS amount,sum(vol) AS volume,
        sum(a*a*sign(delta))/nullif(sum(a*a),0) - sum(a*sign(delta))/nullif(sum(a),0) AS liq_burst_bias,
        sum(if(delta<0,a,0))/nullif(sum(if(delta<>0,a,0)),0) -
            sum(greatest(-delta,0))/nullif(sum(abs(delta)),0) AS liq_down_absorb,
        sum(a*(2*px-hi-lo)/nullif(hi-lo,0))/nullif(sum(if(hi>lo,a,0)),0) AS liq_close_pressure
    FROM movement GROUP BY 1,2
    """).df()


def minute_year(db, archives, keys, year, end):
    paths = sorted(
        p
        for root in archives
        for p in (root / "minute_bars").glob(f"trade_date={year}-*/*.parquet")
        if START <= p.parent.name.split("=")[-1] <= end
    )
    require(paths, "Missing minute sources")
    frames = []
    for i in range(0, len(paths), 32):
        files = paths[i : i + 32]
        db.read_parquet([str(p) for p in files], hive_partitioning=False).filter(
            f"trade_date BETWEEN date '{START}' AND date '{end}'"
        ).create_view("bars", replace=True)
        frames.append(minute_summary(db))
    raw = pd.concat(frames, ignore_index=True)
    raw.trade_date = raw.trade_date.astype("datetime64[ns]")
    reference = db.sql("""
       SELECT d.trade_date,d.instrument_id,d.close,d.amount AS day_amount,d.volume AS day_volume,
              cast(d.source_updated_at AS DATE)<=d.trade_date AS same_day_stamp
       FROM daily_raw d SEMI JOIN events USING(trade_date,instrument_id)
    """).df()
    reference.trade_date = reference.trade_date.astype("datetime64[ns]")
    check = keys.merge(raw, on=KEYS, how="left", validate="one_to_one").merge(
        reference, on=KEYS, how="left", validate="one_to_one"
    )
    valid = check.slots.eq(240) & check.ok.eq(True)
    check.loc[~valid, MINUTE] = np.nan
    match = {}
    for col, daily, tol in [
        ("px", "close", 0.005),
        ("amount", "day_amount", 0.001),
        ("volume", "day_volume", 0.001),
    ]:
        observed = valid & check[daily].gt(0)
        diff = (check[col] - check[daily]).abs()
        ok = diff.le(tol if col == "px" else tol * check[daily])
        match[col] = {
            "checked": int(observed.sum()),
            "within_tolerance": int((ok & observed).sum()),
            "timestamp_verified": int((observed & check.same_day_stamp.eq(True)).sum()),
            "timestamp_verified_matches": int(
                (observed & ok & check.same_day_stamp.eq(True)).sum()
            ),
        }
    return check[KEYS + MINUTE], {
        "bars": int(check.raw_bars.sum()),
        "valid_240": int(valid.sum()),
        "missing_event": int(check.slots.isna().sum()),
        "daily_crosscheck": match,
    }


def fund_summary(db):
    """Exact exchange lags, no carry-forward and no partial window averages."""
    return db.sql("""
    WITH calendar AS (
      SELECT trade_date,row_number() OVER (ORDER BY trade_date) AS seq
      FROM (SELECT DISTINCT trade_date FROM trade_calendar WHERE exchange IN ('XSHE','XSHG'))
    ), wanted AS (
      SELECT e.trade_date,e.instrument_id,n,c0.trade_date AS source_date
      FROM events e JOIN calendar c USING(trade_date)
      CROSS JOIN range(0,11) AS lags(n) JOIN calendar c0 ON c0.seq=c.seq-n
    ), known AS (
      SELECT w.*,f.net_inflow_l+f.net_inflow_xl AS b,f.net_inflow_s AS s,
             f.turnover_value AS a,f.inflow_l+f.outflow_l+f.inflow_xl+f.outflow_xl AS g,
             f.inflow+f.outflow AS u,
             f.main_net_inflow,f.inflow_s-f.outflow_s AS small,
             d.amount,d.close<d.pre_close AS down,d.paused
      FROM wanted w
      LEFT JOIN daily_money_flow f ON f.trade_date=w.source_date AND f.instrument_id=w.instrument_id
        AND f.available_at BETWEEN w.source_date AND w.trade_date
        AND cast(f.source_updated_at AS DATE) BETWEEN w.source_date AND w.trade_date
      LEFT JOIN daily_raw d ON d.trade_date=w.source_date AND d.instrument_id=w.instrument_id
        AND cast(d.source_updated_at AS DATE) BETWEEN w.source_date AND w.trade_date
        AND d.close>0 AND d.pre_close>0
    ), derived AS (
      SELECT *,
        a>0 AND b IS NOT NULL AND s IS NOT NULL AND abs(b-main_net_inflow)<=1 AND abs(s-small)<=1 AS ok,
        a>0 AND g>=0 AND u>0 AND g<=u AS gross_ok,
        if(b*s<0,sign(b)*least(abs(b),abs(s)),0) AS opposed
      FROM known
    )
    SELECT trade_date,instrument_id,
      count(*) AS n_rows, count(distinct n) AS n_distinct,
      count(*) FILTER(n=0 AND a>0) AS same_day,
      count(*) FILTER(n=1 AND a>0) AS prior_day,
      count(*) FILTER(n=0 AND a>0 AND amount>0) AS same_day_checked,
      count(*) FILTER(n=0 AND a>0 AND amount>0 AND abs(amount-a)<=1) AS same_day_matches,
      count(*) FILTER(n=1 AND a>0 AND amount>0) AS prior_day_checked,
      count(*) FILTER(n=1 AND a>0 AND amount>0 AND abs(amount-a)<=1) AS prior_day_matches,
      count(*) FILTER(n=0 AND ok) AS same_day_components,
      count(*) FILTER(n=1 AND ok) AS prior_day_components,
      CASE WHEN count(*) FILTER(n BETWEEN 1 AND 5 AND ok)=5 THEN
        sum(opposed) FILTER (n BETWEEN 1 AND 5)/nullif(sum(a) FILTER(n BETWEEN 1 AND 5),0) END AS flow_opposed_p5,
      CASE WHEN count(*) FILTER(n BETWEEN 1 AND 10 AND ok AND NOT paused AND down IS NOT NULL)=10 THEN
        sum(b) FILTER(n>0 AND down)/nullif(sum(a) FILTER(n>0 AND down),0) END AS flow_absorb_p10,
      CASE WHEN count(*) FILTER(n BETWEEN 0 AND 5 AND gross_ok)=6 THEN
        max(g/nullif(u,0)) FILTER(n=0) - sum(g) FILTER(n BETWEEN 1 AND 5)/
            nullif(sum(u) FILTER(n BETWEEN 1 AND 5),0) END AS flow_block_surprise_t
    FROM derived GROUP BY 1,2
    """).df()


def source_year(db, snapshot, year, end, names):
    for table in names:
        files = [
            str(p)
            for y in (year - 1, year)
            if y >= 2015
            for p in sorted((snapshot / table / f"year={y}").rglob("*.parquet"))
        ]
        base = db.read_parquet(files, hive_partitioning=False).filter(
            f"trade_date BETWEEN date '{START}' AND date '{end}'"
        )
        if table == "daily_money_flow":
            base = base.filter(
                f"available_at <= date '{end}' AND cast(source_updated_at AS DATE)<=date '{end}'"
            )
        base.create_view(table, replace=True)


def compute(keys, fields, stock_root, cutoff=END):
    """Development entry. Later sessions require the independent replay authorization."""
    require(START <= cutoff <= END, "Development cutoff")
    return _compute(keys[KEYS], list(fields), Path(stock_root), cutoff)


def _compute(keys, fields, stock_root, cutoff):
    daily = (
        stock_root / "data" / "datasets" / "hermes-cn-a-2010-20260724-v7-all-features"
    )
    archives = sorted(
        (stock_root / "data" / "source_snapshots").glob(
            "amazingdata-cn-a-close-limit-min1-*"
        )
    )
    require(
        not keys.duplicated(KEYS).any()
        and keys.trade_date.between(START, cutoff).all(),
        "Key bounds",
    )
    require(set(fields) and set(fields) <= set(COLUMNS), "Unregistered features")
    audit = []
    parts = []
    with duckdb.connect(config={"threads": 2, "memory_limit": "3GB"}) as db:
        db.execute("SET TimeZone='Asia/Shanghai'")
        for year, events in keys.groupby(keys.trade_date.dt.year):
            batch = events[KEYS].reset_index(drop=True)
            db.register("events", batch)
            record = {"year": int(year), "rows": len(batch)}
            tables = ["daily_raw"]
            if set(fields) & set(FUND):
                tables.extend(["daily_money_flow", "trade_calendar"])
            source_year(db, daily, year, cutoff, tables)
            out = batch
            if set(fields) & set(FUND):
                x = fund_summary(db)
                require(
                    x.n_rows.eq(x.n_distinct).all(), "Duplicate raw daily observation"
                )
                x.trade_date = x.trade_date.astype("datetime64[ns]")
                record["fund_check"] = {
                    k: int(x[k].sum())
                    for k in x
                    if k.startswith(("same_day", "prior_day"))
                }
                out = out.merge(
                    x[KEYS + FUND], on=KEYS, how="left", validate="one_to_one"
                )
            if set(fields) & set(MINUTE):
                x, record["minutes"] = minute_year(db, archives, batch, year, cutoff)
                out = out.merge(x, on=KEYS, how="left", validate="one_to_one")
            record["observed"] = {k: int(out[k].notna().sum()) for k in fields}
            parts.append(out[KEYS + fields])
            audit.append(record)
            print(year, len(out), record["observed"], flush=True)
    answer = keys.merge(
        pd.concat(parts, ignore_index=True), on=KEYS, how="left", validate="one_to_one"
    )
    pd.testing.assert_frame_equal(
        answer[KEYS], keys.reset_index(drop=True), check_exact=True
    )
    require(not np.isinf(answer[fields]).any().any(), "Infinite value")
    return answer, audit


def replay_approved(keys, approved_columns, *, stock_root, authorization):
    """Caller must supply the independently approved names and a replay-only scope."""
    fields = list(approved_columns)
    require(
        isinstance(authorization, dict)
        and authorization.get("phase") == "REPLAY"
        and authorization.get("scope") == "flow52",
        "No replay authorization",
    )
    through = authorization.get("through", "")
    require(
        isinstance(through, str)
        and re.fullmatch(r"\d{4}-\d{2}-\d{2}", through)
        and END < through <= "2026-07-24",
        "Replay outside permitted period",
    )
    require(
        fields
        and len(set(fields)) == len(fields)
        and set(fields) <= set(COLUMNS)
        and sorted(fields) == sorted(authorization.get("approved_columns", [])),
        "Replay fields not approved",
    )
    clean = keys[KEYS].copy()
    clean.trade_date = pd.to_datetime(clean.trade_date).astype("datetime64[ns]")
    require(clean.trade_date.gt(END).all(), "Reuse original development prefix")
    return _compute(clean, fields, Path(stock_root), through)[0]


def metadata(keys, out, stats, path):
    pd.testing.assert_frame_equal(out[KEYS], keys, check_exact=True)
    dev = out.loc[out.trade_date.ge("2018-01-01")]
    stats_by_column = {}
    for name in COLUMNS:
        valid = dev[name].notna()
        desc, formula, interpretation = DEFINITIONS[name]
        when = "T 15:00" if name in MINUTE else "T 日终"
        window = (
            "T 日 240 个交易分钟"
            if name in MINUTE
            else "T−5 至 T−1"
            if name == FUND[0]
            else "T−10 至 T−1"
            if name == FUND[1]
            else "T−5 至 T"
        )
        stats_by_column[name] = {
            "name": desc,
            "formula": formula,
            "hypothesis": interpretation,
            "unit": "dimensionless",
            "input_window": window,
            "visible_by": when,
            "observed": int(valid.sum()),
            "coverage": float(valid.mean()),
            "first": str(dev.loc[valid, "trade_date"].min().date())
            if valid.any()
            else None,
            "cross_sections_varying": int(
                dev.groupby("trade_date")[name].nunique().gt(1).sum()
            ),
        }
    return {
        "file": path.name,
        "sha256": sha(path),
        "row_count": len(out),
        "ordered_keys_sha256": hashlib.sha256(
            keys.to_csv(index=False).encode()
        ).hexdigest(),
        "key_columns": KEYS,
        "columns": COLUMNS,
        "source_key_columns": KEYS,
        "timezone": "Asia/Shanghai",
        "period": {
            "warmup_from": START,
            "research_from": "2018-01-01",
            "physical_end": END,
            "last_event": str(out.trade_date.max().date()),
            "research_rows": len(dev),
        },
        "definitions": stats_by_column,
        "lineage": {
            "minute": "AmazingData minute_bars. a 为成交额，C/H/L 为收盘/最高/最低价，d 为当分钟收盘价减上一分钟收盘价，首分钟相对自身开盘，s = sign(d)。11:30 与 15:00 尾笔并入前一分钟。使用完整 240 桶，所有 bar_time ≤ event_available_at ≤ 当日 15:00（上海时间）。",
            "flow": "Hermes daily_money_flow. B 为大单与超大单净流入之和，S 为小单净流入，A 为 turnover_value。G 为大单与超大单流入流出之和，U 为全体 inflow 与 outflow 之和，均为人民币元。要求交易日期 ≤ available_at 且不晚于 T，source_updated_at 转上海时间的日期也须在同一范围。大额净流入对照 main_net_inflow，小单净额对照 inflow_s − outflow_s，容差 1 元。",
            "lag": "用沪深两市交易日历的去重交易日序号逐期回溯，不跳过停牌或历史缺口。逆势条件取 daily_raw 当日收盘与前收盘之比的方向，要求未停牌且源更新时间不晚于 T 日终。其他日线仅用于核对，未进入分钟信号计算。",
            "limitations": "分钟量价只能代理成交方向，不能识别委托大小或真实主买方。交易时点来自归档事件可用时间，独立历史首发版本不可恢复。日频资金因子最早在 T 日终可计算，不能解释为 T 收盘即可用。数据晚到、窗口不全、分母为零均留空，未设阈值筛选收益，也没有用历史回填。",
        },
        "check_definitions": {
            "daily_crosscheck": "同日分钟合计成交额及股数相对日线误差不超过 0.1%，收盘价差不超过 0.005 元。timestamp_verified 另要求日线更新不晚于 T。仅作描述，不按核对结果回筛样本。",
            "fund_check": "same_day 与 prior_day 为 T 和 T−1 更新及时且成交额为正的样本。checked 要求两张表均及时并有正成交额，matches 为差额不超过 1 元，components 为资金净额内部恒等式成立。",
        },
        "years": stats,
    }


def main():
    keys = event_keys(BASE)
    frame, stats = compute(keys, COLUMNS, TOP.parents[1], END)
    from study51 import V, OUT, LOCK, seal

    require(not LOCK.exists(), "closed")
    path = V / "flow.parquet"
    if path.exists():
        old = pd.read_parquet(path)
        pd.testing.assert_frame_equal(old, frame, atol=1e-12, rtol=1e-12)
        frame = old
    else:
        frame.to_parquet(path, index=False)
    manifest = metadata(keys, frame, stats, path)
    manifest["file"] = "flow52.parquet"  # original archive name
    seal(OUT / "flow_receipt.json", dict(fields=COLUMNS, sha256=sha(path)))
    target = OUT / "flow_audit.json"
    if target.exists():
        require(json.loads(target.read_text()) == manifest, "Frozen metadata changed")
    else:
        target.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
