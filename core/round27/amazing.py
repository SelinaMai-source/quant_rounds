"""Download the calendar and Round 16 option inputs with the installed SDK."""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path

import pandas as pd

from ..round16.contract import ETF_UNDERLYINGS, OPTION_SECURITY_TYPE
from ..round16.sdk import codes_from, login_kwargs, period_day, query_kline_safe, to_frame
from .io import END, SIGNAL_HISTORY_END, SNAPSHOT_END, IncompleteInputs, file_entry, target_calendar, write_json, write_parquet


@contextmanager
def sdk_output_suppressed():
    """The vendor can log session credentials from Python or native code."""
    sys.stdout.flush()
    sys.stderr.flush()
    with open(os.devnull, "w") as quiet:
        stderr, stdout = os.dup(2), os.dup(1)
        try:
            os.dup2(quiet.fileno(), 1)
            os.dup2(quiet.fileno(), 2)
            with redirect_stdout(quiet), redirect_stderr(quiet):
                yield
        finally:
            os.dup2(stdout, 1)
            os.dup2(stderr, 2)
            os.close(stdout)
            os.close(stderr)


def _calendar(base):
    values = pd.Series(base.get_calendar(market="SH"))
    dates = pd.to_datetime(values.astype(str).str.replace(r"\D", "", regex=True).str[:8], format="%Y%m%d")
    return pd.DataFrame({"trade_date": dates.sort_values().to_numpy()})


def _stamp(day):
    return int(day.strftime("%Y%m%d"))


def _bar_dates(frame):
    dates = pd.to_datetime(frame["kline_time"], errors="coerce").dt.normalize()
    if dates.isna().any():
        raise IncompleteInputs("AmazingData 行情日期解析失败")
    return dates


def acquire_amazing(root: Path):
    import AmazingData as sdk

    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    begin, end = _stamp(SIGNAL_HISTORY_END), _stamp(END)
    paths = []
    problems = []
    try:
        credentials = login_kwargs()
        if not all(name in credentials for name in ("username", "password", "host", "port")):
            raise IncompleteInputs("AmazingData 连接配置缺失")
        with sdk_output_suppressed():
            if not sdk.login(**credentials):
                raise IncompleteInputs("AmazingData SDK 登录失败")
            base = sdk.BaseData()
            info = sdk.InfoData()
            calendar = _calendar(base)
            market = sdk.MarketData(base.get_calendar())
        expected = target_calendar(calendar)
        path = root / "calendar.parquet"
        write_parquet(path, calendar.loc[calendar["trade_date"].between(pd.Timestamp(SIGNAL_HISTORY_END), pd.Timestamp(END))])
        paths.append((path, "trade_date"))
        print(f"AmazingData 交易日历已保存，评价窗 {len(expected)} 天", flush=True)

        etf_path = root / "etf_daily.parquet"
        if not etf_path.is_file():
            with sdk_output_suppressed():
                etf, audit = query_kline_safe(market, list(ETF_UNDERLYINGS), begin=begin, end=end, period=period_day(sdk))
            if not audit.get("ok") or etf.empty:
                raise IncompleteInputs(f"AmazingData ETF 日线缺失（{audit.get('error_class', 'EMPTY')}）")
            etf["trade_date"] = _bar_dates(etf)
            write_parquet(etf_path, etf)
        etf = pd.read_parquet(etf_path)
        observed = pd.DatetimeIndex(etf["trade_date"].drop_duplicates()).sort_values()
        if not expected.difference(observed).empty:
            raise IncompleteInputs("AmazingData ETF 日线缺少评价窗交易日")
        paths.append((etf_path, "trade_date"))
        print(f"AmazingData ETF 日线已保存，{len(etf)} 行", flush=True)

        universe_path = root / "option_codes.parquet"
        local_path = root / "sdk_cache" / "cache"
        local_path.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not universe_path.is_file():
            with sdk_output_suppressed():
                raw = base.get_hist_code_list(security_type=OPTION_SECURITY_TYPE, start_date=begin, end_date=end, local_path=str(local_path))
            codes = sorted(set(codes_from(raw)))
            if not codes:
                raise IncompleteInputs("AmazingData 历史期权合约列表为空")
            write_parquet(universe_path, pd.DataFrame({"code": codes}))
        else:
            codes = pd.read_parquet(universe_path)["code"].tolist()
        paths.append((universe_path, None))
        print(f"AmazingData 历史期权列表已保存，{len(codes)} 个合约", flush=True)

        for offset in range(0, len(codes), 80):
            batch = codes[offset:offset + 80]
            path = root / "option_basic" / f"part-{offset:05d}.parquet"
            if not path.is_file():
                try:
                    with sdk_output_suppressed():
                        data = to_frame(info.get_option_basic_info(batch, local_path=str(local_path), is_local=False))
                except Exception as exc:
                    problems.append(f"option_basic/{offset}: {type(exc).__name__}")
                    continue
                if data.empty:
                    problems.append(f"option_basic/{offset}: EMPTY")
                    continue
                write_parquet(path, data)
            paths.append((path, None))

        for offset in range(0, len(codes), 40):
            batch = codes[offset:offset + 40]
            path = root / "option_daily" / f"part-{offset:05d}.parquet"
            if not path.is_file():
                with sdk_output_suppressed():
                    data, audit = query_kline_safe(market, batch, begin=begin, end=end, period=period_day(sdk))
                if not audit.get("ok"):
                    problems.append(f"option_daily/{offset}: {audit.get('error_class', 'UNKNOWN')}")
                    continue
                data["trade_date"] = _bar_dates(data) if len(data) else pd.Series(dtype="datetime64[ns]")
                write_parquet(path, data)
            paths.append((path, "trade_date"))
            if (offset // 40 + 1) % 20 == 0:
                print(f"AmazingData 期权日线批次 {offset // 40 + 1}/{(len(codes) + 39) // 40}", flush=True)
    except IncompleteInputs as exc:
        problems.append(str(exc))
    except Exception as exc:
        problems.append(f"AmazingData SDK {type(exc).__name__}")

    manifest = {
        "status": "INCOMPLETE" if problems else "COMPLETE",
        "source": "AmazingData SDK",
        "window": [str(SIGNAL_HISTORY_END), str(END)],
        "problems": problems,
        "files": [file_entry(path, root, source="AmazingData SDK", date_column=day) for path, day in paths],
    }
    write_json(root / "manifest.json", manifest)
    return manifest


def acquire_minutes(selection: pd.DataFrame, root: Path):
    import AmazingData as sdk

    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    selection = selection.loc[selection["trade_date"].gt(pd.Timestamp(SNAPSHOT_END))]
    problems = []
    entries = []
    with sdk_output_suppressed():
        if not sdk.login(**login_kwargs()):
            raise IncompleteInputs("AmazingData SDK 登录失败")
        market = sdk.MarketData(sdk.BaseData().get_calendar())
    for day, wanted in selection.groupby("trade_date", sort=True):
        path = root / f"{day.date()}.parquet"
        if not path.is_file():
            codes = wanted["code"].drop_duplicates().tolist()
            blocks = []
            for offset in range(0, len(codes), 40):
                with sdk_output_suppressed():
                    bars, audit = query_kline_safe(
                        market, codes[offset:offset + 40], begin=_stamp(day), end=_stamp(day), period=sdk.constant.Period.min1.value,
                    )
                if audit.get("ok") and not bars.empty:
                    blocks.append(bars)
            if not blocks:
                problems.append({"date": str(day.date()), "missing_codes": codes})
                continue
            bars = pd.concat(blocks, ignore_index=True)
            bars["trade_date"] = _bar_dates(bars)
            bars["bar_time"] = pd.to_datetime(bars["kline_time"])
            if bars["bar_time"].dt.tz is None:
                bars["bar_time"] = bars["bar_time"].dt.tz_localize("Asia/Shanghai")
            bars["bar_time"] = bars["bar_time"].dt.tz_convert("UTC")
            bars = bars.merge(wanted[["code", "instrument_id"]], on="code", how="inner", validate="many_to_one")
            bars = bars.sort_values(["instrument_id", "bar_time"]).reset_index(drop=True)
            if bars.duplicated(["trade_date", "instrument_id", "bar_time"]).any():
                problems.append({"date": str(day.date()), "reason": "duplicate minute bar"})
                continue
            write_parquet(path, bars)
        bars = pd.read_parquet(path, columns=["instrument_id", "trade_date", "bar_time", "close"])
        counts = bars.groupby("instrument_id")["bar_time"].size()
        closes = bars.sort_values("bar_time").groupby("instrument_id")["close"].last()
        expected_close = wanted.set_index("instrument_id")["daily_close"].astype(float)
        missing = sorted(set(wanted["instrument_id"]) - set(counts.index))
        short = counts.loc[counts.lt(240)].index.tolist()
        mismatches = (closes.astype(float) - expected_close).abs().loc[lambda x: x.gt(1e-4)].index.tolist()
        if missing or short or mismatches or not bars["trade_date"].eq(day).all():
            problems.append({"date": str(day.date()), "missing": missing, "short": short,
                             "close_mismatches": mismatches, "date_mismatch": not bars["trade_date"].eq(day).all()})
        entries.append(file_entry(path, root, source="AmazingData minute bars", date_column="trade_date"))
        if len(entries) % 10 == 0:
            print(f"AmazingData 封板股分钟线已保存 {len(entries)} 个交易日", flush=True)
    report = {"status": "INCOMPLETE" if problems or not entries else "COMPLETE", "files": entries, "problems": problems}
    write_json(root / "manifest.json", report)
    return report
