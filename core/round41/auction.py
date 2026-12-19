"""Development-only, close-time minute proxies and an opening-auction data audit.

This reader requests only the two signal keys from the candidate panel. A
missing auction feed must never be replaced by a continuous-trading bar or by a
next-session daily statistic.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from core.paths import STOCK_ROOT
from core.round7.contract import TEN_PANEL

OUT = Path(__file__).resolve().parents[2] / "result" / "round41"
SOURCE = STOCK_ROOT / "data" / "source_snapshots"
FIRST, LAST = pd.Timestamp("2018-01-02"), pd.Timestamp("2023-12-29")
KEY = ["signal_date", "instrument_id"]
UNAVAILABLE = ["auc_amt_to_yest", "auc_gap_per_vol", "auc_920_925_chg"]
COUNT = "fb_open_cnt_1m"
POST = "fb_turnover_after_seal_1m"
FIELDS = [*UNAVAILABLE, COUNT, POST]
LOCAL = "Asia/Shanghai"
TOLERANCE = 0.005
MINUTES = np.r_[np.arange(570, 690), np.arange(780, 900)]
BAR_COLS = ["instrument_id", "bar_time", "event_available_at", "high", "close", "amount"]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def day_check(day):
    day = pd.Timestamp(day)
    require(
        day.tz is None and day.normalize() == day and FIRST <= day <= LAST,
        "Outside development",
    )
    return day


def load_keys():
    columns = ["trade_date", "instrument_id"]
    filters = [("trade_date", ">=", FIRST), ("trade_date", "<=", LAST)]
    x = (
        pq.read_table(
            TEN_PANEL / "candidate_panel.parquet",
            columns=columns,
            filters=filters,
            partitioning=None,
        )
        .to_pandas()
        .rename(columns={"trade_date": "signal_date"})
    )
    require(
        not x.empty and not x.isna().any().any() and not x.duplicated(KEY).any(),
        "Invalid candidate keys",
    )
    require(
        x.signal_date.between(FIRST, LAST).all()
        and x.signal_date.dt.normalize().equals(x.signal_date),
        "Invalid key time",
    )
    return x


def limits(year):
    require(FIRST.year <= year <= LAST.year, "Year outside development")
    paths = list(
        SOURCE.glob(f"amazingdata-cn-a-close-limit-min1-*/selection/year={year}/part.parquet")
    )
    require(len(paths) == 1, "Expected one archived selection per year")
    path = paths[0]
    start = max(FIRST, pd.Timestamp(year, 1, 1)).date()
    end = min(LAST, pd.Timestamp(year, 12, 31)).date()
    x = pq.read_table(
        path,
        columns=["trade_date", "instrument_id", "limit_up"],
        filters=[("trade_date", ">=", start), ("trade_date", "<=", end)],
        partitioning=None,
    ).to_pandas()
    x = x.rename(columns={"trade_date": "signal_date"})
    x["signal_date"] = pd.to_datetime(x.signal_date)
    require(
        not x.duplicated(KEY).any() and x.signal_date.between(FIRST, LAST).all(),
        "Bad limit keys",
    )
    return path.parents[2] / "minute_bars", x


def read_minutes(root, day, instruments):
    day = day_check(day)
    path = root / f"trade_date={day.date()}" / "part.parquet"
    if not path.is_file():
        return None
    start = day.tz_localize(LOCAL).tz_convert("UTC")
    cutoff = start + pd.Timedelta(hours=15)
    return pq.read_table(
        path,
        columns=BAR_COLS,
        partitioning=None,
        use_threads=False,
        filters=[
            ("trade_date", "==", day.date()),
            ("bar_time", ">=", start),
            ("bar_time", "<=", cutoff),
            ("event_available_at", "<=", cutoff),
            ("instrument_id", "in", list(instruments)),
        ],
    ).to_pandas()


def minute_features(high, close, amount, upper):
    """Compute on complete chronological 240-observation rows, censoring bad inputs."""
    high, close, amount = [np.asarray(x, dtype=float) for x in (high, close, amount)]
    cap = np.asarray(upper, dtype=float).reshape(-1, 1)
    require(
        high.shape == close.shape == amount.shape == (len(cap), len(MINUTES)),
        "Invalid minute matrix",
    )
    touched = high >= cap - TOLERANCE
    sealed = close >= cap - TOLERANCE
    prices = (
        np.isfinite(cap[:, 0])
        & (cap[:, 0] > 0)
        & np.isfinite(high).all(1)
        & np.isfinite(close).all(1)
        & (close > 0).all(1)
        & (high >= close - TOLERANCE).all(1)
        & (high <= cap + TOLERANCE).all(1)
        & sealed[:, -1]
        & touched.any(1)
    )
    count = (sealed[:, :-1] & ~sealed[:, 1:]).sum(1).astype(float)
    count[~prices] = np.nan
    # The first minute's aggregate cannot separate pre- and post-touch trades.
    # Exclude that bar from the numerator, retain it in total traded amount.
    after = np.arange(high.shape[1])[None, :] > touched.argmax(1)[:, None]
    total = amount.sum(1)
    valid = prices & np.isfinite(amount).all(1) & (amount >= 0).all(1) & (total > 0)
    ratio = np.full(len(cap), np.nan)
    np.divide(np.where(after, amount, 0.0).sum(1), total, out=ratio, where=valid)
    return count, ratio


def measure(day, panel, minute):
    """Require the two continuous sessions exactly. Never impute a missing minute."""
    day = day_check(day)
    require(
        panel.instrument_id.is_unique and panel.signal_date.eq(day).all(),
        "Cross-session inputs",
    )
    index = pd.Index(panel.instrument_id)
    day_out = panel[KEY].copy().set_index("instrument_id")
    day_out[COUNT] = np.nan
    day_out[POST] = np.nan
    audit = {
        "minute_rows": 0,
        "days_missing_file": int(minute is None),
        "complete_sessions": 0,
        "invalid_price_sessions": 0,
        "final_below_limit": 0,
        "unusable_amount_only": 0,
        "bars_0920": 0,
        "bars_0925": 0,
        "unmatched_limit": int(panel.limit_up.isna().sum()),
    }
    if minute is None or minute.empty:
        return day_out.reset_index(), audit
    bars = minute.sort_values(["instrument_id", "bar_time"], ignore_index=True)
    require(bars.instrument_id.isin(index).all(), "Unknown symbol")
    stamp = pd.DatetimeIndex(bars.bar_time).tz_convert(LOCAL).tz_localize(None)
    available = pd.DatetimeIndex(bars.event_available_at).tz_convert(LOCAL).tz_localize(None)
    require(
        (stamp.normalize() == day).all()
        and (available >= stamp).all()
        and (available <= day + pd.Timedelta(hours=15)).all(),
        "Noncausal timestamp",
    )
    audit.update(
        minute_rows=len(bars),
        bars_0920=int((stamp == day + pd.Timedelta(minutes=560)).sum()),
        bars_0925=int((stamp == day + pd.Timedelta(minutes=565)).sum()),
    )
    sizes = bars.groupby("instrument_id", sort=False).size()
    ids = sizes.index[sizes.eq(len(MINUTES))]
    keep = bars.instrument_id.isin(ids).to_numpy()
    times = (stamp[keep] - day).to_numpy(dtype="timedelta64[ns]").reshape(-1, len(MINUTES))
    good_grid = (times == MINUTES.astype("timedelta64[m]")[None, :]).all(1)
    audit["complete_sessions"] = int(good_grid.sum())
    if good_grid.any():
        keys = ids[good_grid]
        cap = panel.set_index("instrument_id").loc[keys, "limit_up"].to_numpy(dtype=float)
        matrix = (
            bars.loc[keep, ["high", "close", "amount"]]
            .to_numpy(float)
            .reshape(-1, len(MINUTES), 3)[good_grid]
        )
        count, ratio = minute_features(*np.moveaxis(matrix, -1, 0), cap)
        audit["invalid_price_sessions"] = int(np.isnan(count).sum())
        audit["final_below_limit"] = int((matrix[:, -1, 1] < cap - TOLERANCE).sum())
        audit["unusable_amount_only"] = int((np.isfinite(count) & np.isnan(ratio)).sum())
        day_out.loc[keys, COUNT] = count
        day_out.loc[keys, POST] = ratio
    return day_out.reset_index(), audit


def process(task):
    root, day, panel = task
    bars = read_minutes(root, day, panel.instrument_id)
    return measure(day, panel, bars)


def assemble(keys):
    output = []
    coverage = {}
    with ThreadPoolExecutor(max_workers=4) as workers:
        for year, part in keys.groupby(keys.signal_date.dt.year):
            root, bounds = limits(int(year))
            panel = part.merge(bounds, on=KEY, how="left", validate="one_to_one")
            tasks = (
                (root, day, group) for day, group in panel.groupby("signal_date", sort=True)
            )
            data = []
            audits = []
            for x, entry in workers.map(process, tasks):
                data.append(x)
                audits.append(entry)
            annual = pd.concat(data, ignore_index=True)
            output.append(annual)
            coverage[str(year)] = {
                "keys": len(part),
                "days": len(data),
                **{k: int(v) for k, v in pd.DataFrame(audits).sum().items()},
                **{k: int(annual[k].notna().sum()) for k in [COUNT, POST]},
            }
    merged = keys.merge(
        pd.concat(output, ignore_index=True),
        on=KEY,
        how="left",
        validate="one_to_one",
        sort=False,
    )
    for column in UNAVAILABLE:
        merged[column] = np.nan
    require(merged[KEY].equals(keys[KEY].reset_index(drop=True)), "Key coverage changed")
    require(merged[POST].dropna().between(0, 1).all(), "Post-touch amount fraction")
    require(merged[COUNT].dropna().ge(0).all(), "Open count")
    return merged[KEY + FIELDS], coverage


def main():
    keys = load_keys()
    frame, annual = assemble(keys)
    path = OUT / "private" / "auction.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        frame.to_parquet(path, index=False)
    restored = pd.read_parquet(
        path, filters=[("signal_date", ">=", FIRST), ("signal_date", "<=", LAST)]
    )
    pd.testing.assert_frame_equal(frame, restored, check_exact=True)
    audit = {
        "status": "PARTIAL_MINUTE_PROXIES_ONLY",
        "period": [str(FIRST.date()), str(LAST.date())],
        "keys": len(frame),
        "days": frame.signal_date.nunique(),
        "source": "AmazingData close-limit selection and one-minute bars. Signal keys from the unfiltered candidate universe.",
        "available_at": "Signal day close, 15:00 Asia/Shanghai. No next-session data read.",
        "fields_available": [COUNT, POST],
        "fields_unavailable": UNAVAILABLE,
        "coverage": {k: int(frame[k].notna().sum()) for k in FIELDS},
        "annual": annual,
        "notes": {
            "auction": "Local archive lacks an independently identified 09:25 matched amount or volume and a 09:20 indicative price. The 09:30 interval cannot isolate auction executions. These fields are null throughout.",
            "h1_auction_volume_ratio": "Vendor OCVP is a daily ratio from a same-day close-limit subset. It is neither an auction notional nor admissible next-day pre-open data. Joining next-day coverage would condition on the future close.",
            "fb_touch_count": "Vendor UP_LIMIT_REACHED_TIMES and repeated minute highs measure touches. Neither is used as a count of reopenings.",
            COUNT: "Adjacent minute closes transition from the limit to below it. Half-cent tolerance. Lunch is skipped. Intraminute breaks and opening auction transitions are unobservable.",
            POST: "Traded amount strictly after the first minute whose high touches the upper limit, divided by the sum across all 240 bars. The first touched bar is excluded from the numerator. This measures a touch, not a confirmed queue lock.",
            "validity": "Require the exact 09:30–11:29 and 13:00–14:59 local grids, positive prices, valid upper bound and final close at the limit. Amount must be complete and nonnegative with positive daily sum. Missing inputs remain null.",
            "availability": "Historical archive timestamps document session coverage. They do not certify original vendor delivery latency or revision history.",
        },
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }
    (OUT / "auction_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(audit["status"], audit["keys"], audit["coverage"])


if __name__ == "__main__":
    main()
