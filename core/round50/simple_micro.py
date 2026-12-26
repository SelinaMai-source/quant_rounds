"""Build three same-session features on the frozen event keys.

From the worktree root, set TOP to the local project directory then run
    python core/round50/simple_micro.py --out result/round50/private

Only date and instrument are read from the input panel. All input bars
must belong to a complete 240-minute grid and be known by 15:00 local time.
"""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

KEYS = ["trade_date", "instrument_id"]
NAMES = ["seal_vol_decay", "reseal_max_dd", "up_down_min_vol_ratio"]
FIELDS = ["open", "high", "low", "close", "volume", "amount"]
START = pd.Timestamp("2015-01-01")
DEV = pd.Timestamp("2018-01-02")
END = pd.Timestamp("2023-12-29")
SLOTS = np.r_[np.arange(570, 690), np.arange(780, 900)]
SESSION = "Asia/Shanghai"
LIMIT_TOLERANCE = 0.005001  # half a price tick, allowing for source rounding


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_keys(path):
    source = pq.ParquetFile(path)
    i = source.schema.names.index("trade_date")
    for j in range(source.num_row_groups):
        s = source.metadata.row_group(j).column(i).statistics
        require(
            s
            and s.has_min_max
            and s.null_count == 0
            and START <= pd.Timestamp(s.min) <= pd.Timestamp(s.max) <= END,
            "Development-only panel required",
        )
    keys = pd.read_parquet(
        path, columns=KEYS, filters=[("trade_date", ">=", START), ("trade_date", "<=", END)]
    )
    require(
        len(keys) == source.metadata.num_rows
        and not keys.isna().any().any()
        and not keys.duplicated().any()
        and keys.trade_date.eq(keys.trade_date.dt.normalize()).all(),
        "Bad event keys",
    )
    return keys.sort_values(KEYS, ignore_index=True)


def compute(opening, high, low, close, volume, amount, cap):
    """First touch is a high. First seal is a close. Never use the first touch bar's low."""
    data = [opening, high, low, close, volume, amount]
    require(all(z.shape == (len(cap), 240) for z in data), "Minute shape")
    price_ok = np.logical_and.reduce([np.isfinite(z).all(1) & (z > 0).all(1) for z in data[:4]])
    price_ok &= (low <= close).all(1) & (close <= high).all(1)
    cap_ok = price_ok & np.isfinite(cap) & (cap > 0)
    limit = np.where(cap_ok, cap, np.inf)[:, None]
    hit = high >= limit - LIMIT_TOLERANCE
    sealed = close >= limit - LIMIT_TOLERANCE
    t, s = hit.argmax(1), sealed.argmax(1)
    slot = np.arange(240)[None, :]
    # Closing print is known to occur at/after first touch. Within-bar low may precede it.
    after_low = np.where(slot > t[:, None], low, np.inf).min(1)
    trough = np.minimum(close[np.arange(len(t)), t], after_low)
    depth = np.where(
        hit.any(1) & (t < 239) & cap_ok, np.maximum(0, 1 - trough / limit[:, 0]), np.nan
    )

    elapsed = slot - s[:, None]
    early = np.where(sealed & (elapsed > 0) & (elapsed <= 30), volume, 0).sum(1)
    late = np.where(sealed & (slot >= 210), volume, 0).sum(1)
    volume_ok = np.isfinite(volume).all(1) & (volume >= 0).all(1)
    decay = np.divide(
        late,
        early,
        out=np.full(len(s), np.nan),
        where=cap_ok & sealed.any(1) & volume_ok & (early > 0),
    )

    previous = np.column_stack((opening[:, 0], close[:, :-1]))
    up = np.where(close > previous, amount, 0).sum(1)
    down = np.where(close < previous, amount, 0).sum(1)
    both = price_ok & np.isfinite(amount).all(1) & (amount >= 0).all(1) & (up > 0) & (down > 0)
    pressure = np.full(len(cap), np.nan)
    pressure[both] = np.log(up[both] / down[both])

    # Diagnostic only. Never export first-close depth as a model feature.
    post_seal = np.where(elapsed > 0, low, np.inf).min(1)
    old = np.where(
        cap_ok & sealed.any(1) & (s < 239), np.maximum(0, 1 - post_seal / limit[:, 0]), np.nan
    )
    return pd.DataFrame(
        {
            "seal_vol_decay": decay,
            "reseal_max_dd": depth,
            "up_down_min_vol_ratio": pressure,
            "complete": 1,
            "touch_precedes_seal": (hit.any(1) & sealed.any(1) & (t < s)).astype(int),
            "deeper_than_post_seal": (depth > old).astype(int),
            "newly_observable": (np.isfinite(depth) & np.isnan(old)).astype(int),
        }
    )


def read(paths, columns, bounds):
    frame = pq.read_table(
        paths, columns=columns, filters=bounds, partitioning=None, use_threads=False
    ).to_pandas(ignore_metadata=True, date_as_object=False)
    frame["trade_date"] = frame.trade_date.astype("datetime64[ns]")
    return frame


def align(bars, group):
    day = bars.trade_date.dt.tz_localize(SESSION)
    slot = (bars.bar_time - day) / pd.Timedelta(minutes=1)
    valid = bars.event_available_at.between(
        bars.bar_time + pd.Timedelta(minutes=1), day + pd.Timedelta(hours=15)
    )
    x = (
        bars.assign(slot=slot)
        .loc[valid & slot.isin(SLOTS)]
        .merge(group[KEYS], on=KEYS, validate="m:1")
    )
    x = x.sort_values([*KEYS, "slot"], ignore_index=True)
    size = x.groupby(KEYS, sort=False).size()
    x = x[np.repeat(size.eq(240).to_numpy(), size.to_numpy())]
    exact = (x.slot.to_numpy().reshape(-1, 240) == SLOTS).all(1)
    keys = size[size.eq(240)].index[exact].to_frame(index=False)
    cap = keys.merge(group, on=KEYS, validate="1:1").limit_up.to_numpy(float)
    matrices = [x[k].to_numpy(float).reshape(-1, 240)[exact] for k in FIELDS]
    return keys.join(compute(*matrices, cap))


def month(job):
    root, group = job
    a, b = group.trade_date.min(), group.trade_date.max()
    require(
        START <= a <= b <= END and a.to_period("M") == b.to_period("M"), "Month out of window"
    )
    paths = []
    for d in sorted(group.trade_date.unique()):
        hit = list(
            root.glob(
                f"amazingdata-cn-a-close-limit-min1-*/minute_bars/trade_date={pd.Timestamp(d).date()}/part.parquet"
            )
        )
        require(len(hit) <= 1, "Ambiguous minute partition")
        paths.extend(hit)
    if not paths:
        return None
    begin = a.tz_localize(SESSION).tz_convert("UTC")
    cut = b.tz_localize(SESSION).tz_convert("UTC") + pd.Timedelta(hours=15)
    bounds = [
        ("trade_date", ">=", a.date()),
        ("trade_date", "<=", b.date()),
        ("bar_time", ">=", begin),
        ("bar_time", "<=", cut),
        ("event_available_at", "<=", cut),
    ]
    bars = read(paths, [*KEYS, "bar_time", "event_available_at", *FIELDS], bounds)
    return align(bars, group)


def build(keys, stock):
    require(keys.trade_date.between(START, END).all(), "Date boundary")
    jobs = []
    daily = stock / "data/datasets/hermes-cn-a-2010-20260724-v7-all-features/daily_raw"
    for y, part in keys.groupby(keys.trade_date.dt.year):
        paths = sorted((daily / f"year={y}").glob("month=*/*.parquet"))
        a, b = part.trade_date.min(), part.trade_date.max()
        limits = read(
            paths,
            [*KEYS, "limit_up"],
            [("trade_date", ">=", a.date()), ("trade_date", "<=", b.date())],
        )
        joined = part.merge(limits, on=KEYS, validate="1:1")
        require(len(joined) == len(part), "Missing daily limit")
        jobs.extend(
            (stock / "data/source_snapshots", g)
            for _, g in joined.groupby(joined.trade_date.dt.month)
        )
    with ThreadPoolExecutor(4) as pool:
        rows = pd.concat(pool.map(month, jobs), ignore_index=True)
    return keys.merge(rows, on=KEYS, how="left", validate="1:1")


def main(base, stock, out):
    keys = load_keys(base)
    require(
        len(keys) == 77179 and keys.trade_date.ge(DEV).sum() == 49946, "Unexpected universe"
    )
    data = build(keys, stock)
    out.mkdir(exist_ok=True, parents=True)
    values = data[KEYS + NAMES]
    require(
        values[KEYS].equals(keys) and not np.isinf(values[NAMES]).any().any(), "Invalid values"
    )
    file = out / "simple_micro.parquet"
    values.to_parquet(file, index=False)
    pd.testing.assert_frame_equal(
        pd.read_parquet(file, filters=[("trade_date", ">=", START), ("trade_date", "<=", END)]),
        values,
        check_exact=True,
    )
    stats = []
    for year, rows in data.groupby(data.trade_date.dt.year):
        for name in NAMES:
            stats.append(
                {
                    "year": year,
                    "feature": name,
                    "rows": len(rows),
                    "complete": int(rows.complete.sum()),
                    "valid": int(rows[name].count()),
                    "coverage": rows[name].notna().mean(),
                }
            )
    pd.DataFrame(stats).to_csv(out / "simple_micro_coverage.csv", index=False)
    dev = data[data.trade_date >= DEV]
    audit = {
        "rows": len(data),
        "development_rows": len(dev),
        "first": str(data.trade_date.min().date()),
        "last": str(data.trade_date.max().date()),
        "input_sha256": digest(base),
        "sha256": digest(file),
        "availability": "240 unique minute bars known by 15:00 Asia/Shanghai",
        "seal_vol_decay": "Sealed volume during final 30 slots divided by sealed volume during slots 1 to 30 after the first minute close at limit, clipped to the session. Zero denominator is missing.",
        "reseal_max_dd": "First high at limit. Fractional drop from limit to the minimum of the touch-minute close and subsequent lows. Missing if no later minute exists.",
        "up_down_min_vol_ratio": "Natural log of rising / falling minute turnover. Direction uses prior close, or current open at the first minute. Flat bars excluded. Both sides must be positive.",
        "development_counts": {
            k: int(dev[k].sum())
            for k in [
                "complete",
                "touch_precedes_seal",
                "deeper_than_post_seal",
                "newly_observable",
            ]
        },
        "valid": {k: int(dev[k].count()) for k in NAMES},
        "coverage": {k: float(dev[k].notna().mean()) for k in NAMES},
    }
    (out / "simple_micro_audit.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(audit))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path)
    p.add_argument("--stock", type=Path)
    p.add_argument("--out", type=Path, default=Path("result/round50/private"))
    args = p.parse_args()
    top = Path(os.environ["TOP"]) if not (args.base and args.stock) else None
    main(
        args.base
        or top / "research/round49_additive_core_expansion/result/round49/private/base.parquet",
        args.stock or top.parents[1],
        args.out,
    )
