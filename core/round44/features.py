"""Point-in-time pure factor columns for the original two training and candidate panels.

Generate development with python -m core.round44.features --end 2023-12-31.
Only request 2026-07-24 for a separate post-freeze replay. Opening, exit,
label, position and model data are never inputs to candidate selection here.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from core.paths import RESULT_ROOT, SNAPSHOT_RELATIVE, STOCK_ROOT
from core.round41 import auction, daily, sector

ROOT = Path(__file__).resolve().parents[4] / "result" / "round35_r7_v1" / "data"
OUT = RESULT_ROOT / "round44"
SNAP = STOCK_ROOT / SNAPSHOT_RELATIVE
MINUTES = STOCK_ROOT / "data" / "source_snapshots"
FIRST = pd.Timestamp("2013-01-01")
WARM = pd.Timestamp("2012-01-01")
DEV = pd.Timestamp("2023-12-31")
FULL = pd.Timestamp("2026-07-24")
DAY, ID = sector.KEY
KEY = [DAY, ID]
MINUTE = ["fb_open_count", "fb_after_seal_amt_ratio"]
DAILY = daily.FEATURES[:3]
SECTOR = [sector.RANK, sector.HIGH]
MONEY = ["flow_xl_l_spread", "flow_open_share", "flow_close_share"]
FACTORS = [*MINUTE, DAILY[0], *SECTOR, *DAILY[1:], *MONEY]
FLOW_COLS = ["net_inflow_xl", "net_inflow_l", "net_in_open", "net_in_close", "turnover_value"]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_end(end):
    end = pd.Timestamp(end)
    require(end in (DEV, FULL), "Unexpected release horizon")
    return end


def read(path, fields, filters):
    return pq.read_table(
        path, columns=fields, filters=filters, partitioning=None, use_threads=False
    ).to_pandas(ignore_metadata=True, date_as_object=False)


def dated(frame):
    frame = frame.rename(columns={"trade_date": DAY})
    frame[DAY] = frame[DAY].astype("datetime64[ns]")
    return frame


def keys(end):
    frames = []
    for name in ("five_train", "ten_train", "five_candidates", "ten_candidates"):
        part = dated(
            read(
                ROOT / f"{name}.parquet",
                daily.KEY,
                [("trade_date", ">=", FIRST), ("trade_date", "<=", end)],
            )
        )
        require(
            not part.empty
            and not part.duplicated(KEY).any()
            and part[DAY].between(FIRST, end).all(),
            "Invalid original keys",
        )
        frames.append(part)
    return (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates()
        .sort_values(KEY, ignore_index=True)
    )


def annual(table, cols, y, end, extra=()):
    left = max(WARM, pd.Timestamp(y, 1, 1))
    right = min(end, pd.Timestamp(y, 12, 31))
    require(left <= right, "Partition outside release horizon")
    base = SNAP / table / f"year={y}"
    if table == "trade_calendar":
        paths = sorted(base.glob("*.parquet"))
    else:
        paths = []
        for month in range(left.month, right.month + 1):
            monthly = sorted((base / f"month={month:02d}").glob("*.parquet"))
            require(bool(monthly), f"Missing {table} partition")
            paths.extend(monthly)
    require(bool(paths), "Missing trading calendar")
    data = dated(
        read(
            paths,
            ["trade_date", *cols],
            [("trade_date", ">=", left.date()), ("trade_date", "<=", right.date()), *extra],
        )
    )
    require(data[DAY].between(left, right).all(), "Unexpected source dates")
    return data


def calendar(end):
    frame = pd.concat(
        [annual("trade_calendar", ["exchange"], y, end) for y in range(WARM.year, end.year + 1)]
    )
    days = [
        pd.DatetimeIndex(frame.loc[frame.exchange.eq(ex), DAY]).sort_values()
        for ex in ["XSHG", "XSHE"]
    ]
    require(
        days[0].equals(days[1]) and days[0].is_unique and days[0][-1] <= end,
        "Invalid exchange calendar",
    )
    return days[0]


def industry(end):
    table = SNAP / "industry_membership"
    fields = [ID, "industry_id", "classification", "effective_from", "known_at"]
    where = [("known_at", "<=", end.date()), ("effective_from", "<=", end.date())]
    active = read(table, fields, where)
    closed = read(
        table, [*fields, "effective_to"], [*where, ("effective_to", "<=", end.date())]
    )
    return active.merge(closed, on=fields, how="left", validate="1:1")


def daily_features(signals, bars, days):
    """Use the same dated adjustment, VWAP, suspension and volatility rules as before."""
    ids = pd.Index(bars[ID].unique()).union(signals[ID].unique(), sort=False)
    col = days.get_indexer(bars[DAY])
    signal_col = days.get_indexer(signals[DAY])
    require((col >= 0).all() and (signal_col >= 120).all(), "Calendar mismatch or short warmup")
    positions = np.zeros((len(ids), len(days)), dtype=np.int32)
    positions[ids.get_indexer(bars[ID]), col] = np.arange(len(bars)) + 1
    require(np.count_nonzero(positions) == len(bars), "Duplicate market key")
    raw = {}
    for c in daily.RAW + daily.ADJ:
        values = np.r_[np.nan, bars[c].to_numpy(dtype=float, na_value=np.nan)]
        values[~np.isfinite(values)] = np.nan
        raw[c] = values
    output = signals[KEY].copy()
    values = np.empty((len(signals), 3))
    idx = ids.get_indexer(signals[ID])
    for start in range(0, len(signals), 2048):
        s = slice(start, start + 2048)
        loc = positions[idx[s, None], signal_col[s, None] - np.arange(120, -1, -1)]
        values[s] = daily._window(raw, loc)[0][:, :3]
    output[DAILY] = values
    return output


def flow_values(frame):
    """Date and source clock must agree. Missing updates and later revisions stay missing."""
    observed = frame.source_updated_at
    require(
        isinstance(observed.dtype, pd.DatetimeTZDtype), "Source clock must include time zone"
    )
    local = observed.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    valid = frame.available_at.eq(frame[DAY]) & local.dt.normalize().eq(frame[DAY])
    turnover = frame.turnover_value.where(
        valid & np.isfinite(frame.turnover_value) & frame.turnover_value.gt(0)
    )
    output = frame[KEY].copy()
    output[MONEY[0]] = (frame.net_inflow_xl - frame.net_inflow_l) / turnover
    output[MONEY[1]] = frame.net_in_open / turnover
    output[MONEY[2]] = frame.net_in_close / turnover
    output[MONEY] = output[MONEY].where(np.isfinite(output[MONEY]))
    return output


def flows(signals, y, end):
    if y < 2014:
        return signals[KEY].assign(**{c: np.nan for c in MONEY})
    end_utc = (end + pd.Timedelta(days=1)).tz_localize("Asia/Shanghai").tz_convert("UTC")
    frame = annual(
        "daily_money_flow",
        [ID, *FLOW_COLS, "available_at", "source_updated_at"],
        y,
        end,
        [("available_at", "<=", end.date()), ("source_updated_at", "<", end_utc)],
    )
    selected = signals[KEY].merge(frame, on=KEY, how="left", validate="1:1")
    return flow_values(selected)


def limits(bars, days, year):
    """All currently active limit-up closes, with consecutive-session streaks."""
    eligible = (
        bars.paused.eq(False)
        & bars.volume.gt(0)
        & bars.limit_up.between(0, 99999, inclusive="neither")
    )
    sealed = bars.close.sub(bars.limit_up).abs().le(0.005001)
    z = bars.loc[eligible & sealed, KEY + ["open", "limit_up"]].sort_values([ID, DAY]).copy()
    z["session"] = days.get_indexer(z[DAY])
    require(z.session.ge(0).all(), "Unknown session")
    z["high_board"] = z.groupby(ID).session.diff().eq(1)
    return z.loc[z[DAY].dt.year.eq(year)].drop(columns="session").reset_index(drop=True)


def minute_values(bars, market):
    """All 240 regular slots, with no intraminute interpolation or first-touch bar allocation."""
    base = bars[DAY].dt.tz_localize("Asia/Shanghai")
    delta = bars.bar_time - base
    ns = delta.to_numpy(dtype="timedelta64[ns]").astype("int64")
    slot = ns // 60_000_000_000
    regular = np.isin(slot, auction.MINUTES) & (ns % 60_000_000_000 == 0)
    known = bars.event_available_at.between(
        bars.bar_time + pd.Timedelta(minutes=1), base + pd.Timedelta(hours=15)
    )
    x = bars.loc[regular & known, KEY + ["high", "close", "amount"]].assign(
        slot=slot[regular & known]
    )
    x = x.sort_values([*KEY, "slot"], ignore_index=True)
    size = x.groupby(KEY, sort=False).size()
    full = size.eq(240)
    x = x.loc[np.repeat(full.to_numpy(), size.to_numpy())]
    grid = x.slot.to_numpy().reshape(-1, 240)
    valid = (grid == auction.MINUTES[None, :]).all(axis=1)
    key = size.loc[full].index[valid].to_frame(index=False)
    indexed = key.merge(market[KEY + ["open", "limit_up"]], on=KEY, how="left", validate="1:1")
    matrix = x[["high", "close", "amount"]].to_numpy(dtype=float).reshape(-1, 240, 3)[valid]
    high, close, amount = np.moveaxis(matrix, -1, 0)
    cap = indexed.limit_up.to_numpy(float)
    count, ratio = auction.minute_features(high, close, amount, cap)
    good = (np.isfinite(close) & (close > 0)).all(axis=1)
    sealed = np.abs(close - cap[:, None]) <= 0.005001
    first = sealed.argmax(axis=1) + 1
    on_open = (first == 1) & (np.abs(indexed.open.to_numpy(float) - cap) <= 0.005001)
    key[sector.FIRST] = np.where(good & sealed.any(axis=1), np.where(on_open, 0, first), np.nan)
    key[MINUTE[0]] = count
    key[MINUTE[1]] = ratio
    return key


def minute_month(market):
    first, last = market[DAY].min(), market[DAY].max()
    require(first.to_period("M") == last.to_period("M"), "Unexpected month span")
    paths = []
    for day in sorted(market[DAY].unique()):
        match = list(
            MINUTES.glob(
                f"amazingdata-cn-a-close-limit-min1-*/minute_bars/trade_date={pd.Timestamp(day).date()}/part.parquet"
            )
        )
        require(len(match) <= 1, "Ambiguous minute data")
        paths.extend(match)
    if not paths:
        return market[KEY].assign(**{c: np.nan for c in [*MINUTE, sector.FIRST]})
    cut = last.tz_localize("Asia/Shanghai").tz_convert("UTC") + pd.Timedelta(hours=15)
    bars = dated(
        read(
            paths,
            ["trade_date", *auction.BAR_COLS],
            [
                ("trade_date", ">=", first.date()),
                ("trade_date", "<=", last.date()),
                ("bar_time", "<=", cut),
                ("event_available_at", "<=", cut),
            ],
        )
    )
    return minute_values(bars, market)


def sector_features(market, memberships):
    selection = sector.assign_sector(market, memberships)
    months = [part for _, part in market.groupby(market[DAY].dt.month)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        intraday = pd.concat(pool.map(minute_month, months), ignore_index=True)
    merged = selection.merge(intraday, on=KEY, how="left", validate="1:1")
    return sector.rank_and_assist(merged)[KEY + MINUTE + SECTOR]


def raw_year(y, end):
    raw = annual("daily_raw", [ID, *daily.RAW], y, end)
    adjusted = annual("daily_post_adjusted", [ID, *daily.ADJ], y, end)
    require(raw[KEY].equals(adjusted[KEY]), "Market and adjustment keys differ")
    raw[daily.ADJ] = adjusted[daily.ADJ]
    return raw


def build(end):
    end = check_end(end)
    universe = keys(end)
    sessions = calendar(end)
    members = industry(end)
    carry = None
    years = []
    for y in range(WARM.year, end.year + 1):
        prices = raw_year(y, end)
        days = sessions[sessions.year == y]
        require(len(days) > 0, "Missing annual calendar")
        if carry is not None:
            bars = pd.concat([carry, prices], ignore_index=True)
            signals = universe.loc[universe[DAY].dt.year.eq(y), KEY]
            market = limits(bars, sessions, y)
            selected = sector_features(market, members)
            computed = daily_features(signals, bars, sessions)
            combined = computed.merge(selected, on=KEY, how="left", validate="1:1").merge(
                flows(signals, y, end), on=KEY, how="left", validate="1:1"
            )
            years.append(combined)
            print(y, len(signals), {c: int(combined[c].count()) for c in FACTORS}, flush=True)
            del bars
        carry = prices.loc[prices[DAY].isin(days[-120:])].copy()
    output = pd.concat(years, ignore_index=True)[KEY + FACTORS]
    require(output[KEY].equals(universe), "Missing or extra signal dates")
    require(not np.isinf(output[FACTORS].to_numpy()).any(), "Invalid factor value")
    return output


def run(end, out=OUT):
    end = check_end(end)
    folder = Path(out) / "private"
    path = folder / ("features_dev.parquet" if end == DEV else "features_full.parquet")
    result = build(end)
    if end == FULL:
        prefix = pd.read_parquet(folder / "features_dev.parquet")
        pd.testing.assert_frame_equal(
            prefix, result.loc[result[DAY].le(DEV)].reset_index(drop=True), check_exact=True
        )
    folder.mkdir(parents=True, exist_ok=True)
    result.to_parquet(path, index=False)
    receipt = {
        "name": path.name,
        "end": str(end.date()),
        "rows": len(result),
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }
    print(json.dumps(receipt), flush=True)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--end", choices=["2023-12-31", "2026-07-24"], required=True)
    run(parser.parse_args().end)
