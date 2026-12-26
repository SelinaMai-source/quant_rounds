"""Independent event-by-event replay of four daily indicators on a fixed sample.

Run from the worktree root with --snapshot pointing to the daily tables.
Only event keys, their four stored outputs, raw quotes, date-specific adjustment
factors and exchange sessions enter this audit. The production module is not used.
"""

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DATE, ID = "trade_date", "instrument_id"
FIELDS = [
    "hist_limit_cnt_120d",
    "hist_limit_premium_250d",
    "dist_to_120d_high",
    "vol_ratio_5_60",
]
START, END = date(2013, 1, 1), date(2023, 12, 29)
SEED, SIZE = 5004, 256
TOL = 1e-12


def require(test, reason):
    if not test:
        raise ValueError(reason)


def source(root, table, cols, start, end, names=None):
    require(START <= start <= end <= END, "Date outside permitted sessions")
    files = []
    for year in range(start.year, end.year + 1):
        part = root / table / f"year={year}"
        files.extend(sorted(part.rglob("*.parquet")))
    terms = [(DATE, ">=", start), (DATE, "<=", end)]
    if names is not None:
        terms.append((ID, "in", list(names)))
    frame = pq.read_table(
        files,
        columns=[DATE, *cols],
        filters=terms,
        partitioning=None,
        use_threads=False,
        pre_buffer=False,
    ).to_pandas(use_threads=False)
    frame[DATE] = pd.to_datetime(frame[DATE]).dt.date
    require(not frame.empty and frame[DATE].between(start, end).all(), "Quote date boundary")
    return frame


def events(path):
    p = pq.ParquetFile(path)
    for i in range(p.num_row_groups):
        info = p.metadata.row_group(i).column(p.schema.names.index(DATE)).statistics
        require(
            info
            and info.has_min_max
            and info.null_count == 0
            and date(2015, 1, 1)
            <= pd.Timestamp(info.min).date()
            <= pd.Timestamp(info.max).date()
            <= END,
            "Input panel must stop in development",
        )
    panel = pq.read_table(
        path,
        columns=[DATE, ID, *FIELDS],
        partitioning=None,
        use_threads=False,
        filters=[(DATE, ">=", pd.Timestamp("2015-01-01")), (DATE, "<=", pd.Timestamp(END))],
    ).to_pandas(use_threads=False)
    require(
        len(panel) == 77179
        and not panel.duplicated([DATE, ID]).any()
        and panel[ID].notna().all(),
        "Key contract",
    )
    panel[DATE] = panel[DATE].dt.date
    return panel.sort_values([DATE, ID], ignore_index=True)


def sample(rows, year):
    selected = [rows.sample(n=SIZE, random_state=SEED + year), rows.iloc[[0, -1]]]
    # Include rare combinations of missing and present values.
    for _, group in rows.groupby([rows[c].isna() for c in FIELDS], sort=False):
        selected.append(group.sample(n=min(8, len(group)), random_state=SEED + year))
    return pd.concat(selected).drop_duplicates([DATE, ID]).sort_values([DATE, ID])


def traded(q):
    return q is not None and q.paused == 0 and q.amount > 0 and q.close > 0


def hit(q):
    return traded(q) and q.limit_up > 0 and abs(q.close - q.limit_up) <= 0.00500001


def complete(rows):
    return all(traded(q) or (q is not None and q.paused == 1) for q in rows)


def replay(history, today, counts):
    """history contains exactly T−250...T−1. The final possible premium opens on T."""
    require(len(history) == 250, "Lookback")
    prior = history[-120:]
    amounts = history[-60:]
    count = premium = distance = ratio = math.nan
    if complete(prior):
        count = sum(hit(q) for q in prior)
        active = [q for q in prior if traded(q)]
        if (
            traded(today)
            and today.adjustment_factor > 0
            and active
            and all(q.high > 0 and q.adjustment_factor > 0 for q in active)
        ):
            # Normalize past highs into T-day raw price units before taking their max.
            reference = max(
                q.high * (q.adjustment_factor / today.adjustment_factor) for q in active
            )
            distance = today.close / reference - 1
            counts["changing_adjustment_120"] += int(
                any(q.adjustment_factor != today.adjustment_factor for q in active)
            )
    if complete(amounts):
        turnover = [0.0 if q.paused == 1 else float(q.amount) for q in amounts]
        gross = math.fsum(turnover)
        if gross > 0:
            ratio = 12 * math.fsum(turnover[-5:]) / gross
        counts["paused_session_60"] += int(any(q.paused == 1 for q in amounts))
    if complete(history) and complete([today]):
        gaps = []
        for index, q in enumerate(history):
            if not hit(q):
                continue
            after = history[index + 1] if index < 249 else today
            if traded(after) and after.open > 0 and after.pre_close > 0:
                gaps.append((after.open - after.pre_close) / after.pre_close)
                counts["premiums_maturing_on_signal_date"] += int(index == 249)
            elif after.paused == 1:
                counts["skipped_paused_following_session"] += 1
        if gaps:
            premium = statistics.fmean(gaps)
        else:
            counts["no_mature_premium"] += 1
    else:
        counts["incomplete_251"] += 1
    counts["signal_day_limit_excluded"] += int(hit(today))
    return count, premium, distance, ratio


def verify(snapshot, calendar, sample_rows, checks):
    # Map immutable date keys explicitly. Do not assume raw and adjusted row order.
    left = calendar[calendar.index(sample_rows[DATE].min()) - 250]
    right = sample_rows[DATE].max()
    names = sample_rows[ID].unique()
    bars = source(
        snapshot,
        "daily_raw",
        [ID, "open", "high", "close", "pre_close", "paused", "amount", "limit_up"],
        left,
        right,
        names,
    )
    adj = source(snapshot, "daily_post_adjusted", [ID, "adjustment_factor"], left, right, names)
    joined = bars.merge(adj, on=[DATE, ID], how="left", validate="1:1")
    quotes = {(q.trade_date, q.instrument_id): q for q in joined.itertuples(index=False)}
    counts = Counter()
    for row in sample_rows.itertuples(index=False):
        t = calendar.index(row.trade_date)
        dates = calendar[t - 250 : t]
        require(len(dates) == 250 and dates[-1] < row.trade_date, "History reaches signal date")
        history = [quotes.get((d, row.instrument_id)) for d in dates]
        expected = replay(history, quotes.get((row.trade_date, row.instrument_id)), counts)
        for col, value in zip(FIELDS, expected):
            saved = getattr(row, col)
            if math.isnan(value) and math.isnan(saved):
                checks[col]["both_missing"] += 1
            else:
                require(
                    math.isfinite(value) and math.isfinite(saved) and abs(saved - value) <= TOL,
                    f"Mismatch at {row.trade_date} {row.instrument_id} {col}",
                )
                checks[col]["both_observed"] += 1
                checks[col]["max_abs_error"] = max(
                    abs(saved - value), checks[col]["max_abs_error"]
                )
    return dict(counts)


def main(snapshot, path, out):
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    table = source(snapshot, "trade_calendar", ["exchange"], START, END)
    a, b = [sorted(table.loc[table.exchange.eq(s), DATE]) for s in ("XSHE", "XSHG")]
    require(a == b and len(set(a)) == len(a), "Exchange calendar")
    panel = events(path)
    yr = panel[DATE].map(lambda x: x.year)
    annual = {}
    checks = {k: {"both_missing": 0, "both_observed": 0, "max_abs_error": 0.0} for k in FIELDS}
    for y in range(2015, 2024):
        rows = panel.loc[yr == y]
        subset = sample(rows, y)
        coverage = verify(snapshot, a, subset, checks)
        annual[y] = {
            "population": len(rows),
            "checked": len(subset),
            "first": str(subset[DATE].min()),
            "last": str(subset[DATE].max()),
            "cases": coverage,
        }
        print(y, len(subset), flush=True)
    total = sum(v["checked"] for v in annual.values())
    require(
        all(k["both_observed"] + k["both_missing"] == total for k in checks.values()),
        "Comparison count",
    )
    with path.open("rb") as f:
        input_hash = hashlib.file_digest(f, "sha256").hexdigest()
    summary = {
        "status": "PASS",
        "panel_sha256": input_hash,
        "yearly": annual,
        "fields": checks,
        "checked_rows": total,
        "checked_cells": 4 * total,
        "development_rows": sum(annual[y]["checked"] for y in range(2018, 2024)),
        "tolerance_absolute": TOL,
        "random_rows_per_year": SIZE,
        "seed_plus_year": SEED,
        "extra_rows": "First and last event key per year, up to eight examples per missingness pattern, deduplicated.",
        "calendar_start": str(a[0]),
        "calendar_end": str(a[-1]),
        "clock": "Count and peak from T-120 to T-1. Premium events T-250 to T-1, next exchange opening by T. Turnover through T-1.",
        "scope": "Sampled event-time calculation and missingness. Historical source revisions are not independently verified.",
    }
    out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(checks))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument(
        "--panel", type=Path, default=Path("result/round50/private/simple_daily.parquet")
    )
    p.add_argument("--out", type=Path, default=Path("summary_daily.json"))
    args = p.parse_args()
    main(args.snapshot, args.panel, args.out)
