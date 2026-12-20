"""Verify the historical pre-event concentration series against its original daily inputs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from core.paths import SNAPSHOT_RELATIVE, STOCK_ROOT

ROOT = Path(__file__).resolve().parents[2]
PUBLISHED = ROOT.parent / "round38_factor_v3/result/round38_factor_v3"
ARCHIVE = ROOT.parents[1] / "result/round38_factor_v3/private"
NATIVE = ROOT.parents[1] / "result/round35_r7_v1"
SNAPSHOT = STOCK_ROOT / SNAPSHOT_RELATIVE
KEYS = ["trade_date", "instrument_id"]
START = pd.Timestamp("2015-01-01")
CUT = pd.Timestamp("2026-07-24")
WARMUP = pd.Timestamp("2014-01-01")
ARCHIVE_MANIFEST = "58fd0d0b13a0753154f39890e9124d8931f8b56e3d57bd47bde845b8191bdc78"
NATIVE_MANIFEST = "d0a805bf6443860afaaf11b0e133d4f54b88f160283e5b5ad88ce4295ea6a957"
EXTRAS = "3476295c16ffae6a08370254b2cb91f55618af0089a156f92815dc1ac7d907cc"
KEY_SHA = "b9433d8a76abaec26521cb4ba603c0dd46e9db77124610013062021bbe288e67"
VALUE_SHA = "09d858db6d35de807fbf28ed1d06a0541afbcd518c40247b8c30f10a9cdf00a9"


def _verify(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Changed HHI source: {path.name}")


def _read(path, expected):
    _verify(path, expected)
    return json.loads(path.read_text())


def _digest(frame):
    return hashlib.sha256(
        pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()
    ).hexdigest()


def _slice(path, expected, columns=KEYS):
    _verify(path, expected)
    result = pd.read_parquet(
        path, columns=columns, filters=[("trade_date", ">=", START), ("trade_date", "<=", CUT)]
    )
    if result[KEYS].isna().any().any() or result.duplicated(KEYS).any():
        raise ValueError("Missing or duplicate native HHI keys")
    return result.sort_values(KEYS, ignore_index=True)


def _active(raw, valuation):
    active = raw.paused.eq(False) & raw.volume.gt(0) & raw.pre_close.gt(0) & raw.close.gt(0)
    usable = valuation.available_at.le(valuation.trade_date) & valuation.turnover_rate.ge(0)
    # Keep the active observation even when its valuation is unavailable.
    values = valuation.loc[usable, [*KEYS, "turnover_rate", "source_updated_at"]].copy()
    values["updated"] = (
        values.pop("source_updated_at")
        .dt.tz_convert("Asia/Shanghai")
        .dt.tz_localize(None)
        .dt.normalize()
    )
    return raw.loc[active, KEYS].merge(values, on=KEYS, how="left", validate="one_to_one")


def _calculate(bars, keys, history=None):
    ordered = bars.sort_values(KEYS[::-1], ignore_index=True)
    loc = pd.MultiIndex.from_frame(ordered[KEYS]).get_indexer(pd.MultiIndex.from_frame(keys))
    if (loc < 0).any():
        raise ValueError("Unmatched active HHI event")
    if history is not None:
        # Reproduce the archived 61-observation packing to check rolling-sum roundoff.
        prior = loc[:, None] - np.arange(60, -1, -1)
        same_stock = (prior >= 0) & (
            ordered.instrument_id.to_numpy()[prior.clip(min=0)]
            == keys.instrument_id.to_numpy()[:, None]
        )
        history.append(
            np.where(
                same_stock,
                ordered.turnover_rate.to_numpy(dtype=float)[prior.clip(min=0)],
                np.nan,
            )
        )
    rows = loc[:, None] - np.arange(1, 21)
    pos = rows.clip(min=0)
    valid = (rows >= 0) & (
        ordered.instrument_id.to_numpy()[pos] == keys.instrument_id.to_numpy()[:, None]
    )
    event = keys.trade_date.to_numpy()[:, None]
    if np.any(valid & (ordered.trade_date.to_numpy()[pos] >= event)):
        raise ValueError("Invalid pre-event window")
    turnover = np.where(valid, ordered.turnover_rate.to_numpy(dtype=float)[pos], np.nan)
    total = turnover.sum(axis=1)
    result = np.divide(
        (turnover**2).sum(axis=1), total**2, out=np.full(len(keys), np.nan), where=total > 0
    )
    updated_later = valid & (ordered.updated.to_numpy()[pos] > event)
    count = int((updated_later.any(axis=1) & np.isfinite(result)).sum())
    return result, count


def _bars(files, year):
    def read(table, extra):
        entries = [f for f in files if f["table"] == table and f"/year={year}/" in f["path"]]
        parts = []
        for item in entries:
            path = SNAPSHOT / item["path"]
            _verify(path, item["sha256"])
            parts.append(
                pq.read_table(
                    path,
                    columns=KEYS + extra,
                    partitioning=None,
                    filters=[
                        ("trade_date", ">=", WARMUP.date()),
                        ("trade_date", "<=", CUT.date()),
                    ],
                ).to_pandas(date_as_object=False)
            )
        result = pd.concat(parts, ignore_index=True)
        result["trade_date"] = result.trade_date.astype("datetime64[ns]")
        return result

    return _active(
        read("daily_raw", ["paused", "volume", "pre_close", "close"]),
        read("daily_valuation", ["turnover_rate", "available_at", "source_updated_at"]),
    )


def _rebuild(files, frame):
    # Retain prior active observations across calendar boundaries and long suspensions.
    tail = None
    blocks, revised, history = [], 0, []
    for year in range(WARMUP.year, CUT.year + 1):
        bars = _bars(files, year)
        if tail is not None:
            bars = pd.concat([tail, bars], ignore_index=True)
        current = frame.loc[frame.trade_date.dt.year.eq(year), KEYS]
        if len(current):
            values, n = _calculate(bars, current, history)
            blocks.append(values)
            revised += n
        tail = (
            bars.sort_values("trade_date").groupby("instrument_id", sort=False).tail(60).copy()
        )
    result = np.concatenate(blocks)
    archived = frame.hhi_pre.to_numpy()
    lag = pd.Series(np.concatenate(history).reshape(-1)).shift(1)
    total = lag.rolling(20).sum()
    replay = ((lag**2).rolling(20).sum() / total.where(total > 0) ** 2).to_numpy()[60::61]
    np.testing.assert_array_equal(replay, archived)
    np.testing.assert_allclose(result, archived, atol=1e-11, rtol=0, equal_nan=True)
    return float(np.nanmax(np.abs(archived - result))), revised


def load():
    """Return the unscaled archived values after checking every eligible training and forecast key."""
    hashes = _read(PUBLISHED / "sha256.json", ARCHIVE_MANIFEST)
    source = _read(PUBLISHED / "sources.json", hashes["sources.json"])
    definition = _read(PUBLISHED / "recipes.json", hashes["recipes.json"])["hhi_pre"][
        "definition"
    ]
    snap = _read(SNAPSHOT / "manifest.json", source["snapshot_sha"])
    _verify(ARCHIVE / "history.npz", source["history_sha"])
    archived_keys = _slice(ARCHIVE / "keys.parquet", source["key_sha"])
    frame = _slice(ARCHIVE / "extras.parquet", EXTRAS, [*KEYS, "hhi_pre"])
    provenance = _read(ROOT / "result/round30_r7_v1/audit/data_sources.json", NATIVE_MANIFEST)
    names = [
        f"data/{head}_{kind}.parquet"
        for head in ("five", "ten")
        for kind in ("train", "candidates")
    ]
    inputs = {name: provenance["materialized"][name] for name in names}
    native_keys = (
        pd.concat([_slice(NATIVE / name, sha) for name, sha in inputs.items()])
        .drop_duplicates()
        .sort_values(KEYS, ignore_index=True)
    )
    pd.testing.assert_frame_equal(frame[KEYS], native_keys, check_exact=True)
    pd.testing.assert_frame_equal(frame[KEYS], archived_keys, check_exact=True)
    if _digest(native_keys) != KEY_SHA or _digest(frame) != VALUE_SHA:
        raise ValueError("Historical HHI slice changed")
    err, revised = _rebuild(snap["files"], frame)
    series = frame.set_index(KEYS).hhi_pre.rename("hhi_pre20")
    return series, {
        "origin": "Round38 hhi_pre",
        "formula": "sum(turnover_rate ** 2) / sum(turnover_rate) ** 2",
        "window": "20 prior active observations excluding T, no missing values, positive denominator",
        "recipe_window_including_event": definition["window"],
        "clock": "available_at <= observation date",
        "vintage_limit": "Daily availability only. Later source updates cannot establish historical revision vintages.",
        "valid_windows_with_later_source_update": revised,
        "warmup": str(WARMUP.date()),
        "first": str(frame.trade_date.min().date()),
        "last": str(frame.trade_date.max().date()),
        "rows": len(frame),
        "valid": int(series.count()),
        "direct_formula_max_abs_error": err,
        "archived_rolling_replay_exact": True,
        "snapshot_sha256": source["snapshot_sha"],
        "history_sha256": source["history_sha"],
        "archive_manifest_sha256": ARCHIVE_MANIFEST,
        "archive_key_sha256": source["key_sha"],
        "recipes_sha256": hashes["recipes.json"],
        "extras_sha256": EXTRAS,
        "key_sha256": KEY_SHA,
        "sha256": VALUE_SHA,
        "native_sha256": inputs,
    }
