"""Read the physical development slice before any indicator or account work."""

import json
from datetime import date
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from zyquant.data import DataSnapshot

from core.paths import RESULT_ROOT, SNAPSHOT_RELATIVE, stock_path

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / ".private/turnover"
OUT = ROOT / "result/round25_turnover"
START = date(2018, 1, 1)
END = date(2023, 12, 31)
WARM = date(2017, 1, 1)
KEY = ["trade_date", "instrument_id"]
SIG = ["signal_date", "instrument_id"]
BASE = RESULT_ROOT / "round22_3/candidates/R223_E0"
MAN = OUT / "frozen_manifest.json"


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, x):
    path.write_text(json.dumps(x, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def validate():
    if digest(MAN) != "daa4b9aeb1cab7d694d33d0013d1d9db03d71091cf8d2d19a65e546e65986f31":
        raise ValueError("Preregistered declaration changed")


def verify():
    validate()
    receipt = json.loads((OUT / "inputs.json").read_text())
    for name, checksum in receipt["files"].items():
        if digest(PRIVATE / name) != checksum:
            raise ValueError("Development slice changed")
    return receipt


def baseline(name, columns):
    col = "trade_date" if name == "nav" else "signal_date"
    frame = pd.read_parquet(
        BASE / (name + ".parquet"),
        columns=columns,
        filters=[(col, ">=", pd.Timestamp(START)), (col, "<=", pd.Timestamp(END))],
    )
    if not frame[col].between(pd.Timestamp(START), pd.Timestamp(END)).all():
        raise ValueError("Outside slice")
    return frame


def available(x):
    at = pd.to_datetime(x.available_at)
    if at.dt.tz is not None:
        at = at.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    return at.dt.normalize().le(x.trade_date)


def main():
    validate()
    PRIVATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    pred = baseline("predictions", SIG + ["score"]).set_index(SIG, verify_integrity=True)
    frozen = baseline("overlayed", SIG + ["score", "allocation_multiplier"]).set_index(
        SIG, verify_integrity=True
    )
    # Frozen zero-budget dates are absent from the order overlay only.
    enabled = pred.index.get_level_values(0).isin(frozen.index.get_level_values(0))
    pd.testing.assert_series_equal(
        pred.loc[enabled, "score"].sort_index(), frozen.score.sort_index(), check_exact=True
    )
    if not frozen.allocation_multiplier.notna().all():
        raise ValueError("Missing allocations")
    frozen = pred.join(frozen[["allocation_multiplier"]])
    frozen.reset_index().to_parquet(PRIVATE / "slots.parquet", index=False)
    baseline("nav", ["trade_date", "total_asset"]).to_parquet(
        PRIVATE / "anchor.parquet", index=False
    )
    ids = pred.index.get_level_values(1).unique()
    path = stock_path(SNAPSHOT_RELATIVE)
    snap = DataSnapshot(path, verify_hashes=False)
    cal = (
        ds.dataset(path / "trade_calendar", format="parquet")
        .to_table(
            columns=["trade_date"],
            filter=(ds.field("trade_date") >= WARM) & (ds.field("trade_date") <= END),
        )
        .to_pandas()
        .trade_date
    )
    sessions = pd.DatetimeIndex(pd.to_datetime(cal).drop_duplicates().sort_values())
    seen = []
    counts = []
    sources = ["slots.parquet", "anchor.parquet"]
    for y in range(2017, 2024):

        def read(name, fields, year=y):
            f = snap.table(
                name,
                start=date(year, 1, 1),
                end=date(year, 12, 31),
                cutoff=END,
                fields=KEY + fields,
            )
            f.trade_date = pd.to_datetime(f.trade_date)
            if not f.trade_date.dt.year.eq(year).all():
                raise ValueError("Wrong year")
            return f

        daily = read(
            "daily_raw",
            [
                "open",
                "high",
                "low",
                "close",
                "pre_close",
                "volume",
                "paused",
                "limit_up",
                "limit_down",
            ],
        )
        seen.extend(daily.trade_date.unique())
        original = daily[daily.trade_date.ge(pd.Timestamp(START) - pd.Timedelta(days=30))]
        prices = f"quotes-{y}.parquet"
        original.to_parquet(PRIVATE / prices, index=False)
        val = read(
            "daily_valuation",
            ["turnover_rate", "circulating_shares", "available_at", "source_updated_at"],
        )
        d = daily[daily.instrument_id.isin(ids) & daily.paused.eq(False) & daily.volume.gt(0)]
        f = d[KEY + ["volume"]].merge(val, on=KEY, how="left", validate="one_to_one")
        ok = available(f)
        valid = ok & f.turnover_rate.ge(0) & np.isfinite(f.turnover_rate)
        f["turnover_rate"] = f.turnover_rate.where(valid)
        ratio = (f.turnover_rate * f.circulating_shares / f.volume).where(
            f.circulating_shares.gt(0)
        )
        revision = (
            pd.to_datetime(f.source_updated_at, utc=True)
            .dt.tz_convert("Asia/Shanghai")
            .dt.tz_localize(None)
            .dt.normalize()
        )
        counts.append(
            {
                "year": y,
                "active": len(f),
                "missing_or_late_timestamp": int((~ok).sum()),
                "invalid_or_unavailable": int((~valid).sum()),
                "vendor_updated_later": int(revision.gt(f.trade_date).sum()),
                "turnover_median": float(f.turnover_rate.median()),
                "scale_pairs": int(ratio.notna().sum()),
                "rate_vs_volume_over_circulating": float(ratio.median()),
            }
        )
        field = f"active-{y}.parquet"
        f[KEY + ["turnover_rate"]].to_parquet(PRIVATE / field, index=False)
        sources.extend([prices, field])
        print("Filtered", y, len(f), flush=True)
    if not pd.DatetimeIndex(sorted(set(seen))).equals(sessions):
        raise ValueError("Calendar mismatch")
    if not pred.index.get_level_values(0).isin(sessions).all():
        raise ValueError("Invalid signal date")
    pd.DataFrame(counts).to_csv(OUT / "data_audit.csv", index=False)
    dump(
        OUT / "inputs.json",
        {
            "snapshot": snap.metadata.dataset_id,
            "fingerprint": snap.metadata.fingerprint,
            "calendar": "daily_raw dates equal to trade_calendar union",
            "trading_days": len(sessions),
            "field": "daily_valuation.turnover_rate",
            "start": str(START),
            "end": str(END),
            "observed_end": str(sessions.max().date()),
            "signals": len(pred),
            "enabled_signals": int(enabled.sum()),
            "candidate_days": pred.index.get_level_values(0).nunique(),
            "enabled_days": frozen.dropna().index.get_level_values(0).nunique(),
            "files": {name: digest(PRIVATE / name) for name in sources},
        },
    )
