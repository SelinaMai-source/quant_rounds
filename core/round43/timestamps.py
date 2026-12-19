"""Check both auction archives independently of all account returns.

No holding-period label, future outcome, or derived holdout trading factor is
needed. The matching timestamp is a lower bound on delivery, never an order time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from core.paths import SNAPSHOT_RELATIVE, stock_path
from core.round40.contract import KEY, RISK, digest, require, save

from .capture import keys
from .registry import OUT, PRIVATE

BY = ["next1_date", "code"]
FIELDS = [
    "trade_time",
    "code",
    "trading_phase_code",
    "amount",
    "volume",
    "num_trades",
    "last",
    "open",
    "pre_close",
    "ask_price1",
    "bid_price1",
    "ask_volume1",
    "bid_volume1",
]
TIME = pd.Timedelta("09:25:00")


def marks(x):
    """Identify one unambiguous virtual price and first published opening match per key."""
    x = x.copy()
    x["next1_date"] = x.trade_time.dt.normalize()
    clock = x.trade_time - x.next1_date
    phase = x.trading_phase_code.fillna("").str.strip().str[:1]
    virtual = (
        x.ask_price1.gt(0)
        & x.ask_price1.eq(x.bid_price1)
        & x.ask_volume1.gt(0)
        & x.ask_volume1.eq(x.bid_volume1)
        & x[["open", "last", "amount", "volume", "num_trades"]].eq(0).all(axis=1)
        & (
            phase.eq("")
            | (phase.eq("C") & x.code.str.endswith(".SH"))
            | (phase.eq("O") & x.code.str.endswith(".SZ"))
        )
    )
    v = x.loc[virtual & clock.between(pd.Timedelta("09:19:30"), pd.Timedelta("09:20:00"))]
    v = v.loc[v.trade_time.eq(v.groupby(BY).trade_time.transform("max"))]
    indicative = v.groupby(BY).ask_price1.agg(["first", "nunique"])
    indicative = indicative["first"].where(indicative["nunique"].eq(1))
    m = x.loc[clock.ge(TIME) & x[["volume", "amount", "num_trades", "open"]].gt(0).all(axis=1)]
    m = m.loc[m.trade_time.eq(m.groupby(BY).trade_time.transform("min"))]
    conflict = (
        m.groupby(BY)[["open", "volume", "amount", "pre_close"]]
        .nunique(dropna=False)
        .gt(1)
        .any(axis=1)
    )
    m = m.drop_duplicates(BY).set_index(BY)
    valid = (
        ~conflict
        & (m.amount - m.open * m.volume).abs().le(1.0000001)
        & (~m["last"].gt(0) | (m["last"] - m.open).abs().le(1e-7))
    )
    data = x.groupby(BY).size().to_frame("frames")
    data["virtual"] = indicative
    for col in ("open", "pre_close", "trade_time"):
        data[col] = m[col].where(valid)
    return data


def daily(keys):
    root = stock_path(SNAPSHOT_RELATIVE) / "daily_raw"
    pieces = []
    for y, g in keys.groupby(keys.next1_date.dt.year):
        lo, hi = g.next1_date.min().date(), g.next1_date.max().date()
        files = sorted((root / f"year={y}").rglob("*.parquet"))
        z = pq.read_table(
            files,
            columns=["trade_date", "instrument_id", "paused", "open", "pre_close"],
            filters=[("trade_date", ">=", lo), ("trade_date", "<=", hi)],
            partitioning=None,
        ).to_pandas(date_as_object=False)
        z["next1_date"] = z.trade_date.astype("datetime64[ns]")
        merged = g.merge(
            z.drop(columns="trade_date"),
            on=["next1_date", "instrument_id"],
            validate="one_to_one",
            how="left",
        )
        pieces.append(merged.rename(columns={"open": "bar_open", "pre_close": "bar_pre_close"}))
    return pd.concat(pieces, ignore_index=True).set_index(BY, verify_integrity=True)


def audit(dev):
    name = "dev_auction" if dev else "holdout"
    root = PRIVATE / name
    inputs = keys(dev)
    stored = pd.read_parquet(root / "keys.parquet")
    pd.testing.assert_frame_equal(
        inputs, stored[inputs.columns], check_dtype=False, check_exact=True
    )
    days = sorted(inputs.next1_date.unique())
    catalog = {}
    batches = []
    for n in range(0, len(days), 50):
        pieces = []
        for d in days[n : n + 50]:
            f = root / "snapshots" / f"{d.date()}.parquet"
            require(f.is_file() and not f.is_symlink(), "Missing capture " + str(d.date()))
            catalog[f.name] = digest(f)
            pieces.append(pd.read_parquet(f, columns=FIELDS))
        data = pd.concat(pieces, ignore_index=True)
        offset = data.trade_time - data.trade_time.dt.normalize()
        require(
            offset.between(
                pd.Timedelta("09:15:00"), pd.Timedelta("09:30:00"), inclusive="left"
            ).all(),
            "Invalid auction hour",
        )
        batches.append(marks(data))
    raw = pd.concat(batches, verify_integrity=True)
    x = daily(inputs)
    require(raw.index.isin(x.index).all() and x.paused.notna().all(), "Unknown security")
    x = x.join(raw)
    x["at_open"] = x.index.get_level_values(0) + TIME
    ok = x.trade_time.notna()
    x["on_second"] = ok & x.trade_time.eq(x.at_open)
    x["late"] = ok & x.trade_time.gt(x.at_open)
    x["complete_inputs"] = ok & x.virtual.notna() & x.pre_close.gt(0)
    x["pre_match_proven"] = False
    require((x.late | x.on_second).equals(ok), "Earlier official print")
    for name2 in ("open", "pre_close"):
        discrepancy = (x[name2] - x["bar_" + name2]).abs()
        x[name2 + "_mismatch"] = ok & ~discrepancy.le(1e-7)
    x = x.reset_index()
    if dev:
        observed = pd.read_parquet(root / "auction_features.parquet").set_index(BY)
        joined = observed.reindex(pd.MultiIndex.from_frame(x[BY]))
        for a, b in [("open", "matched_price"), ("virtual", "indicative_0920")]:
            np.testing.assert_allclose(x[a], joined[b], equal_nan=True, atol=1e-9, rtol=0)
        pd.testing.assert_series_equal(
            x.trade_time,
            joined.match_trade_time.where(joined.matched_price.notna()).reset_index(drop=True),
            check_names=False,
            check_dtype=False,
        )
    save(root / "raw_hashes.json", catalog)
    x.to_parquet(root / "timing.parquet", index=False, compression="zstd")
    return x, {
        "files": len(catalog),
        "raw_registry": digest(root / "raw_hashes.json"),
        "timing": digest(root / "timing.parquet"),
        "keys": digest(root / "keys.parquet"),
    }


def summary(x):
    match = x.trade_time.notna()
    return {
        "sessions": x.next1_date.nunique(),
        "keys": len(x),
        "raw": int(x.frames.notna().sum()),
        "official": int(match.sum()),
        "paused": int(x.paused.sum()),
        "missing_unpaused": int((~match & ~x.paused).sum()),
        "virtual": int(x.virtual.notna().sum()),
        "late": int(x.late.sum()),
        "same_second_unproven": int(x.on_second.sum()),
        "late_over_three_sec": int((x.trade_time > x.at_open + pd.Timedelta(seconds=3)).sum()),
        "complete_inputs": int(x.complete_inputs.sum()),
        "complete_late": int((x.complete_inputs & x.late).sum()),
        "complete_same_second": int((x.complete_inputs & x.on_second).sum()),
        "pre_match": int(x.pre_match_proven.sum()),
        "open_mismatch": int(x.open_mismatch.sum()),
        "pre_close_mismatch": int(x.pre_close_mismatch.sum()),
    }


def run():
    require((OUT / "development_lock.json").exists(), "Audit after development freeze")
    d, dm = audit(True)
    h, hm = audit(False)
    x = pd.concat([d, h], ignore_index=True)
    pred = pd.read_parquet(RISK, columns=KEY)
    idx = pd.MultiIndex.from_frame(x[["trade_date", "instrument_id"]])
    frozen = pd.MultiIndex.from_frame(pred[KEY])
    require(idx.is_unique and frozen.isin(idx).all(), "Missing R7 order support")
    report = {
        "dev": summary(d),
        "holdout": summary(h),
        "total": summary(x),
        "r7_rows": summary(x[idx.isin(frozen)]),
        "last_candidate_entry": str(x.next1_date.max().date()),
        "last_signal": str(pred.signal_date.max().date()),
        "last_reference_mark": "2026-07-24",
        "dev_files": dm,
        "holdout_files": hm,
        "source": "AmazingData Level 1. Exchange-local stamps, no receipt times or order-sequencing proofs. No post-2023 return labels or derived auction factors in the availability audit.",
    }
    save(OUT / "timestamp_audit.json", report)
    pd.DataFrame(
        [{"year": year, **summary(frame)} for year, frame in x.groupby(x.next1_date.dt.year)]
    ).to_csv(OUT / "timing_annual.csv", index=False)
    print(report["total"])


if __name__ == "__main__":
    run()
