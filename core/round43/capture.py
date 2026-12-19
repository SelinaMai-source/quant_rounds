"""Read-only Level 1 auction capture. No labels, account data or SDK logs in output."""

import argparse
import os
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import pandas as pd

from core.round40.contract import PANEL, ROOT, require

PRIVATE = ROOT / "result/round43/private"


def write(x, path):
    pending = path.with_suffix(".part")
    x.to_parquet(pending, index=False, compression="zstd")
    pending.replace(path)


def keys(dev=False):
    lo, hi = ("2018-01-03", "2023-12-29") if dev else ("2024-01-01", "2026-07-24")
    x = pd.read_parquet(
        PANEL,
        columns=["trade_date", "instrument_id", "next1_date"],
        filters=[
            ("trade_date", ">=", pd.Timestamp("2018-01-02")),
            ("next1_date", ">=", pd.Timestamp(lo)),
            ("next1_date", "<=", pd.Timestamp(hi)),
        ],
    )
    require(
        not x.duplicated(["next1_date", "instrument_id"]).any()
        and x.next1_date.gt(x.trade_date).all(),
        "Entry session",
    )
    x["code"] = x.instrument_id.str[:6] + x.instrument_id.str[6:].map(
        {".XSHE": ".SZ", ".XSHG": ".SH"}
    )
    require(x.code.str.fullmatch(r"[0-9]{6}\.(SH|SZ)").all(), "Code format")
    return x.sort_values(["next1_date", "instrument_id"], ignore_index=True)


def index_capture(ad, md):
    folder = PRIVATE / "index"
    folder.mkdir(mode=0o700, exist_ok=True)
    for code in ("000905.SH", "000852.SH"):
        success = True
        for name, a, b in [("dev", 20180102, 20231229), ("holdout", 20240101, 20260724)]:
            path = folder / (code + "_" + name + ".parquet")
            if path.is_file():
                continue
            try:
                response = md.query_kline(
                    [code], begin_date=a, end_date=b, period=ad.constant.Period.day.value
                )
                data = response[code]
                require(len(data) > 0 and "close" in data, "Index missing")
                news(code, name, len(data), list(data.columns), data.index.name)
                write(data.reset_index(), path)
            except Exception as err:  # noqa: BLE001 - redact third-party session details
                news(code, name, type(err).__name__)
                success = False
                break
        if success:
            return


def capture(md):
    dst = PRIVATE / "holdout"
    folder = dst / "snapshots"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    ref = keys()
    write(ref, dst / "keys.parquet")
    queue = list(ref.groupby("next1_date"))
    news("keys", len(ref), "sessions", len(queue))
    lock = Lock()
    last = [0.0]

    def session(pair):
        day, block = pair
        file = folder / f"{day.date()}.parquet"
        if file.exists():
            return
        stamp = int(day.strftime("%Y%m%d"))
        codes = block.code.tolist()
        parts = []
        for start in range(0, len(codes), 50):
            names = codes[start : start + 50]
            with lock:
                time.sleep(max(0, 0.24 - (time.monotonic() - last[0])))
                last[0] = time.monotonic()
            try:
                response = md.query_snapshot(
                    names,
                    begin_date=stamp,
                    end_date=stamp,
                    begin_time=91500000,
                    end_time=92959999,
                )
                tables = response.get(stamp, response.get(str(stamp), {}))
                for code in names:
                    piece = tables.get(code)
                    if piece is not None and len(piece):
                        require(piece.code.eq(code).all(), "Code changed")
                        parts.append(piece)
            except Exception as err:  # noqa: BLE001 - redact third-party session details
                return type(err).__name__
        if not parts:
            return "Empty"
        x = pd.concat(parts, ignore_index=True)
        x["trade_time"] = pd.to_datetime(x.trade_time)
        require(x.trade_time.dt.normalize().eq(day).all(), "Wrong session")
        x = x[
            x.trade_time.between(
                day + pd.Timedelta("09:15:00"), day + pd.Timedelta("09:30:00"), inclusive="left"
            )
        ]
        require(len(x) > 0, "No auction snapshots")
        write(x, file)
        return None

    failures = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (task, err) in enumerate(zip(queue, pool.map(session, queue), strict=True), 1):
            if err:
                failures += 1
                news("Missing", str(task[0].date()), err)
            if i % 100 == 0:
                news("Completed", i)
    news("Downloaded sessions", len(queue) - failures, "errors", failures)


def restore_symbols(md, root):
    """Resolve old exchange symbols only for absent observations, preserving vendor rows."""
    import pyarrow.parquet as pq

    folder = PRIVATE / "holdout"
    ref = keys()
    missing = []
    for day, g in ref.groupby("next1_date"):
        path = folder / "snapshots" / f"{day.date()}.parquet"
        present = set(pq.ParquetFile(path).read(columns=["code"]).column(0).to_pylist())
        missing.append(g.loc[~g.code.isin(present)])
    gaps = pd.concat(missing)
    if not len(gaps):
        return
    records = pd.read_parquet(
        root / "md_security/part-all.parquet",
        columns=["SECURITY_ID", "TICKER_SYMBOL", "EXCHANGE_CD"],
        filters=[("TICKER_SYMBOL", "in", gaps.code.str[:6].unique().tolist())],
    )
    gaps = gaps.assign(TICKER_SYMBOL=gaps.code.str[:6], EXCHANGE_CD=gaps.instrument_id.str[-4:])
    gaps = gaps.merge(records, on=["TICKER_SYMBOL", "EXCHANGE_CD"], validate="many_to_one")
    changes = pd.read_parquet(
        root / "md_sec_chg/part-all.parquet",
        columns=["SECURITY_ID", "SEC_INFO_TYPE", "VALUE", "BEGIN_DATE"],
        filters=[
            ("SECURITY_ID", "in", gaps.SECURITY_ID.unique().tolist()),
            ("SEC_INFO_TYPE", "==", "0111"),
        ],
    )
    changes["BEGIN_DATE"] = pd.to_datetime(changes.BEGIN_DATE).astype("datetime64[ns]")
    gaps["next1_date"] = gaps.next1_date.astype("datetime64[ns]")
    mapped = pd.merge_asof(
        gaps.sort_values("next1_date"),
        changes.sort_values("BEGIN_DATE"),
        left_on="next1_date",
        right_on="BEGIN_DATE",
        by="SECURITY_ID",
        direction="backward",
    )
    mapped = mapped[
        mapped.VALUE.str.fullmatch(r"[0-9]{6}", na=False)
        & mapped.VALUE.ne(mapped.TICKER_SYMBOL)
    ]
    aliases = folder / "aliases"
    aliases.mkdir(mode=0o700, exist_ok=True)
    write(mapped, aliases / "mapping.parquet")
    recovered = 0
    for row in mapped.itertuples():
        day = row.next1_date
        stamp = int(day.strftime("%Y%m%d"))
        symbol = row.VALUE + row.code[-3:]
        reply = md.query_snapshot(
            [symbol], begin_date=stamp, end_date=stamp, begin_time=91500000, end_time=92959999
        )
        table = reply.get(stamp, reply.get(str(stamp), {})).get(symbol)
        if table is None or not len(table):
            continue
        require(
            table.code.eq(symbol).all()
            and pd.to_datetime(table.trade_time).dt.normalize().eq(day).all(),
            "Mapped ticker clock",
        )
        write(table, aliases / f"{day.date()}-{symbol}.parquet")
        path = folder / "snapshots" / f"{day.date()}.parquet"
        old = pd.read_parquet(path)
        require(not old.code.isin([symbol, row.code]).any(), "Conflicting exchange id")
        write(pd.concat([old, table.assign(code=row.code)], ignore_index=True), path)
        recovered += 1
    news("Historical symbol matches", recovered, "of", len(mapped))


def main():
    import AmazingData as ad
    from dotenv import dotenv_values

    d = dotenv_values(args.credentials, interpolate=False)
    auth = {k: d["AMAZINGDATA_" + k.upper()] for k in ["username", "password", "host", "port"]}
    auth["port"] = int(auth["port"])
    require(ad.login(**auth), "Sign-in failed")
    try:
        md = ad.MarketData(ad.BaseData().get_calendar())
        index_capture(ad, md)
        if not args.index_only:
            capture(md)
            if args.security_master is not None:
                restore_symbols(md, args.security_master)
    finally:
        if callable(getattr(ad, "logout", None)):
            ad.logout(auth["username"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--credentials", type=Path, required=True)
    parser.add_argument("--index-only", action="store_true")
    parser.add_argument("--security-master", type=Path)
    args = parser.parse_args()
    if args.security_master is not None:
        args.security_master = args.security_master.resolve()
    args.credentials = args.credentials.resolve()
    os.umask(0o077)
    PRIVATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    stream = os.fdopen(os.dup(1), "w")

    def news(*items):
        print(*items, file=stream, flush=True)

    with tempfile.TemporaryDirectory(dir=PRIVATE) as tmp:
        os.chdir(tmp)
        with open(os.devnull, "w") as silent:
            os.dup2(silent.fileno(), 1)
            os.dup2(silent.fileno(), 2)
        try:
            main()
        except Exception as err:  # noqa: BLE001 - redact third-party session details
            news(
                type(err).__name__,
                [(x.name, x.lineno) for x in traceback.extract_tb(err.__traceback__)[-4:]],
            )
            raise SystemExit(1) from None
