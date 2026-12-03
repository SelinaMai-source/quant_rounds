"""Full-session realized skewness from the archived one-minute start grid."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from core.paths import stock_path
from core.round27.io import write_json, write_parquet
from core.round28.factors import KEYS
from core.stock_readonly import sha256_file

GRID = np.r_[np.arange(570, 690), np.arange(780, 900)]
SEGMENT_ENDS = np.arange(4, 240, 5)
N3 = "r30_rskew_d"


def skew(close, p0):
    if len(close) != 240 or not np.isfinite(close).all() or (close <= 0).any() or not (p0 > 0):
        return np.nan, np.nan
    marks = np.r_[p0, close[SEGMENT_ENDS]]
    r = np.diff(np.log(marks))
    rv = float(np.dot(r, r))
    return (float(np.sqrt(48) * (r**3).sum() / rv**1.5) if rv > 0 else np.nan, rv)


def archive_path(project, day):
    if day > pd.Timestamp("2026-07-24"):
        return project / f"result/round27/inputs/minutes/{day.date()}.parquet"
    vintage = "20130104-20211231" if day.year < 2022 else "20220104-20260724"
    return stock_path(f"data/source_snapshots/amazingdata-cn-a-close-limit-min1-{vintage}-v1/minute_bars/trade_date={day.date()}/part.parquet")


def _read(path, wanted):
    if not path.exists():
        return pd.DataFrame(columns=["instrument_id", "bar_time", "close"])
    return pd.read_parquet(path, columns=["instrument_id","bar_time","close"],
                           filters=[("instrument_id", "in", list(wanted))])


def compute_day(job):
    project, root, day, candidate = job
    old_path = archive_path(project, day)
    supplement = root / "data/minute_supplement" / f"{day.date()}.parquet"
    codes = candidate["instrument_id"].tolist()
    old = _read(old_path, codes)
    supplement_frame = _read(supplement, codes)
    if len(supplement_frame):
        old = pd.concat([old.loc[~old["instrument_id"].isin(supplement_frame["instrument_id"])], supplement_frame])
    if len(old):
        timestamp = pd.to_datetime(old["bar_time"], utc=True).dt.tz_convert("Asia/Shanghai")
        old["clock"] = timestamp.dt.hour * 60 + timestamp.dt.minute
        old = old.loc[timestamp.dt.normalize().dt.tz_localize(None).eq(day) & timestamp.dt.second.eq(0)
                      & timestamp.dt.microsecond.eq(0)].sort_values(["instrument_id","clock"])
    blocks = {key: grp for key, grp in old.groupby("instrument_id", sort=False)}
    out = []
    for row in candidate.itertuples(index=False):
        name, p0, final = row.instrument_id, row.open, row.close
        data = blocks.get(name)
        factor, variation = np.nan, np.nan
        reason = "MISSING_STOCK_DAY"
        if data is not None:
            if not np.array_equal(data["clock"].to_numpy(), GRID):
                reason = "INCOMPLETE_OR_DUPLICATE_MINUTE_GRID"
            elif not (np.isfinite(final) and pd.notna(p0) and np.isclose(data["close"].iloc[-1], final, rtol=0, atol=1e-4)):
                reason = "DAILY_CLOSE_OR_OPEN_UNAVAILABLE_OR_MISMATCH"
            else:
                factor, variation = skew(data["close"].to_numpy(dtype=float), p0)
                reason = "OK" if np.isfinite(factor) else "ZERO_RV" if variation == 0 else "INVALID_MINUTE_PRICE"
        out.append({"trade_date": day,"instrument_id":name,N3:factor,"r30_d_realized_variance":variation,
                    "r30_d_stock_oc": float(np.log(final/p0)) if p0 > 0 and final > 0 else np.nan, "n3_status":reason,
                    "n3_minute_count": 0 if data is None else len(data)})
    available = [{"day": str(day.date()), "file": str(p), "sha256": sha256_file(p), "bytes":p.stat().st_size}
                 for p in (old_path, supplement) if p.exists()]
    return out, available


def repair_minutes(root, missing):
    """Bound recovery to named missing stock-days with finite retry; keep unknown gaps."""
    if missing.empty:
        return {"attempted_stock_days": 0, "download_files": 0, "status": "LOCAL_ARCHIVE_SUFFICIENT"}
    from core.round27.amazing import _stamp, _bar_dates, sdk_output_suppressed, query_kline_safe, login_kwargs
    import AmazingData as sdk

    stats = {"attempted_stock_days":len(missing), "download_files":0, "remaining_sources":[], "status":"RECOVERY_ATTEMPTED"}
    try:
        with sdk_output_suppressed():
            if not sdk.login(**login_kwargs()):
                stats["status"] = "BLOCKED_DATA_AUTH"
                return stats
            service = sdk.MarketData(sdk.BaseData().get_calendar())
    except Exception as exc:
        stats["status"] = "BLOCKED_DATA_" + type(exc).__name__
        return stats
    target = root/"data/minute_supplement"
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    for day, g in missing.groupby("trade_date"):
        dest = target/f"{day.date()}.parquet"
        if dest.exists():
            continue
        ids = g["instrument_id"].drop_duplicates()
        mapcode = pd.DataFrame({"instrument_id":ids, "code":ids.str.replace(".XSHG", ".SH", regex=False)
                                                                          .str.replace(".XSHE", ".SZ", regex=False)
                                                                          .str.replace(".XBEI", ".BJ", regex=False)})
        parts = []
        names = mapcode["code"].tolist()
        for i in range(0, len(names), 40):
            for attempt in range(2):
                try:
                    with sdk_output_suppressed():
                        frame, audit = query_kline_safe(service, names[i:i+40], begin=_stamp(day), end=_stamp(day),
                                                       period=sdk.constant.Period.min1.value)
                    if audit.get("ok") and not frame.empty:
                        parts.append(frame)
                        break
                except Exception:
                    continue
        if not parts:
            stats["remaining_sources"].append({"day":str(day.date()), "requested": len(ids), "status":"NO_VENDOR_DELIVERY"})
            continue
        frame = pd.concat(parts, ignore_index=True)
        frame["trade_date"] = _bar_dates(frame)
        t = pd.to_datetime(frame["kline_time"])
        if t.dt.tz is None:
            t = t.dt.tz_localize("Asia/Shanghai")
        frame["bar_time"] = t.dt.tz_convert("UTC")
        frame = frame.merge(mapcode, on="code", how="inner", validate="many_to_one")
        write_parquet(dest, frame)
        stats["download_files"] += 1
    stats["download_completed_utc"] = datetime.now(timezone.utc).isoformat()
    return stats


def materialize(project, root, keys, workers):
    quotes = pd.read_parquet(root / "data/market.parquet", columns=KEYS+["open","close"])
    if keys["trade_date"].min() < quotes["trade_date"].min():
        from core.round28.data import dated, sources, table
        old, _, _ = sources(project)
        before = dated(table(old, "daily_raw", start=keys["trade_date"].min().date(),
                              end=(quotes["trade_date"].min()-pd.Timedelta(days=1)).date(), fields=KEYS+["open","close"]))
        quotes = pd.concat([before, quotes], ignore_index=True)
    match = keys.merge(quotes, on=KEYS, validate="one_to_one", how="left")
    tasks = [(project, root, day, block) for day, block in match.groupby("trade_date")]
    rows, paths = [], []
    with ThreadPoolExecutor(max_workers=min(workers,8)) as pool:
        for items, files in pool.map(compute_day, tasks):
            rows.extend(items)
            paths.extend(files)
    frame = pd.DataFrame(rows)
    need = frame.loc[frame["n3_status"].isin(["MISSING_STOCK_DAY","INCOMPLETE_OR_DUPLICATE_MINUTE_GRID","DAILY_CLOSE_OR_OPEN_UNAVAILABLE_OR_MISMATCH"]), KEYS]
    recovery = repair_minutes(root, need)
    if recovery["download_files"]:
        y = set(need["trade_date"])
        revised = []
        with ThreadPoolExecutor(max_workers=min(workers,8)) as pool:
            for vals, files in pool.map(compute_day, [t for t in tasks if t[2] in y]):
                revised.extend(vals)
                paths.extend(files)
        frame = pd.concat([frame.loc[~frame["trade_date"].isin(y)], pd.DataFrame(revised)], ignore_index=True)
    pd.DataFrame(paths).drop_duplicates().to_csv(root/"audit/minute_partitions.csv", index=False)
    frame = frame.sort_values(KEYS).reset_index(drop=True)
    path = root/"private/minute_factors.parquet"
    write_parquet(path, frame)
    statuses = frame["n3_status"].value_counts().to_dict()
    report = {"status": "COMPLETE" if frame[N3].notna().any() else "BLOCKED_DATA",
              "timestamps": "Archived one-minute starts 09:30–11:29 and 13:00–14:59 Asia/Shanghai, closes map to next minute endpoint",
              "last_morning_price": "11:29 bar close = 11:30 grid end; next return ends at 13:05",
              "old_close_reference": "Every positive-coverage stock-day reconciled against authoritative D daily close (CNY/share)",
              "coverage": float(frame[N3].notna().mean()), "states": statuses, "source_partitions": len({p["file"] for p in paths}),
              "sha256": sha256_file(path), "recovery": recovery}
    write_json(root/"audit/minute_factor_inputs.json", report)
    return report
