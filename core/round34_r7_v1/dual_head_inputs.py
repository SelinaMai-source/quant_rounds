"""Verify the archived R7 inputs and supply market history for both heads."""
from datetime import date

import pandas as pd
from zyquant.data import DataSnapshot

from coalpha.data import OHLCV
from coalpha.state import freeze
from core.paths import SNAPSHOT_RELATIVE, stock_path
from core.round27.io import write_parquet
from core.round30_r7_v1.baseline import KEYS
from core.round34_r7_v1 import factor_v1_study as archive_study
from core.stock_readonly import sha256_file

FIRST_TRAIN_KEY = "2015-01-01"
WARMUP_START = date(2014, 1, 1)
ARCHIVE_JOIN = date(2017, 12, 1)
HEAD_NAMES = ("five", "ten")


def historical_market(root, end, *, append=None):
    snapshot = DataSnapshot(stock_path(SNAPSHOT_RELATIVE), verify_hashes=False)
    native_path = root / "data/market.parquet"
    output = root / "private" / f"factor_market_through_{end}.parquet"
    fields = [*KEYS, *OHLCV, "paused"]
    source = {
        "archive_snapshot_fingerprint": snapshot.metadata.fingerprint,
        "source_sha256": sha256_file(native_path), "end": end,
        "warmup_start": WARMUP_START.isoformat(), "archive_join": ARCHIVE_JOIN.isoformat(),
        "append_sha256": sha256_file(append) if append is not None else None,
    }
    receipt = output.with_suffix(".json")
    if output.is_file() and receipt.is_file():
        freeze(receipt, source | {"market_sha256": sha256_file(output)})
        return output

    prior = snapshot.table("daily_raw", start=WARMUP_START, end=date(2017, 11, 30),
                           cutoff=snapshot.metadata.as_of_date, fields=fields)
    recent = pd.read_parquet(native_path, columns=fields, filters=[("trade_date", "<=", pd.Timestamp(end))])
    chunks = [prior, recent]
    if append is not None:
        chunks.append(pd.read_parquet(append, columns=fields))
    bars = pd.concat(chunks, ignore_index=True)
    bars["trade_date"] = pd.to_datetime(bars.trade_date).astype("datetime64[ns]")
    bars = bars.loc[bars.trade_date.le(end), fields].sort_values(KEYS, ignore_index=True)
    if bars.duplicated(KEYS).any() or bars.trade_date.max() != pd.Timestamp(end):
        raise ValueError("Factor-market keys overlap or do not cover the requested final session")
    write_parquet(output, bars)
    freeze(receipt, source | {"market_sha256": sha256_file(output)})
    return output


def factor_history(root, framework, rows, stage, end, workers, *, check, append=None):
    market = historical_market(root, end, append=append)
    receipts = archive_study.compute_factors(framework, root, rows, stage, end, workers, check=check,
                                             market_path=market, heads=HEAD_NAMES, first=FIRST_TRAIN_KEY)
    return receipts, archive_study.values_by_id(root, stage, receipts)
