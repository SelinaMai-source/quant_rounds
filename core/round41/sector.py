"""Point-in-time industry and seal diagnostics, restricted to the development calendar."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from core.paths import SNAPSHOT_RELATIVE, stock_path
from core.round7.contract import TEN_PANEL

OUT = Path(__file__).resolve().parents[2] / "result/round41"
DATA = stock_path(SNAPSHOT_RELATIVE)
MINUTES = stock_path("data/source_snapshots")
START, END = pd.Timestamp("2018-01-02"), pd.Timestamp("2023-12-29")
WARM = pd.Timestamp("2017-12-01")
SWITCH = pd.Timestamp("2021-12-13")
DAY, ID = "signal_date", "instrument_id"
KEY = [DAY, ID]
SECTOR = [DAY, "industry_id"]
FIRST = "fb_first_seal_min"
RANK = "ind_seal_time_rank"
HIGH = "ind_has_high_board"
EXCESS = "ind_d1_gap_excess"
FIELDS = [FIRST, RANK, HIGH, EXCESS]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, columns, filters):
    return pq.read_table(path, columns=columns, filters=filters, partitioning=None).to_pandas(
        ignore_metadata=True, date_as_object=False
    )


def daily(table, columns, start=START, extra=()):
    data = read(
        DATA / table,
        ["trade_date", *columns],
        [("trade_date", ">=", start.date()), ("trade_date", "<=", END.date()), *extra],
    ).rename(columns={"trade_date": DAY})
    data[DAY] = pd.to_datetime(data[DAY]).astype("datetime64[ns]")
    require(data[DAY].between(start, END).all(), "Calendar bounds")
    return data


def candidates():
    # Keep D keys even on the last day. Never materialize a next session beyond the cutoff.
    panel = TEN_PANEL / "candidate_panel.parquet"
    where = [("trade_date", ">=", START), ("trade_date", "<=", END)]
    base = read(panel, ["trade_date", ID, "is_first_board_hard"], where)
    require(base.is_first_board_hard.eq(True).all(), "Non-first-board candidate")
    dated = read(panel, ["trade_date", ID, "next1_date"], where + [("next1_date", "<=", END)])
    require(dated.next1_date.le(END).all(), "Non-development opening")
    return base.merge(dated, how="left", validate="1:1").rename(columns={"trade_date": DAY})[
        KEY + ["next1_date"]
    ]


def memberships():
    # Omit endpoints after the cutoff. Those intervals remain open throughout this study.
    fields = [ID, "industry_id", "classification", "known_at", "effective_from"]
    where = [("known_at", "<=", END.date()), ("effective_from", "<=", END.date())]
    table = DATA / "industry_membership"
    active = read(table, fields, where)
    closed = read(
        table, [*fields, "effective_to"], where + [("effective_to", "<=", END.date())]
    )
    return active.merge(closed, on=fields, how="left", validate="1:1")


def assign_sector(limits, history):
    """Use only releases known by D. Never backcast the revised industry code."""
    data = limits.copy()
    data["classification"] = np.where(data[DAY].lt(SWITCH), "SW_L1:SW", "SW_L1:V2021")
    joined = data[KEY + ["classification"]].merge(
        history, on=[ID, "classification"], how="left"
    )
    known = (
        joined.known_at.le(joined[DAY])
        & joined.effective_from.le(joined[DAY])
        & (joined.effective_to.isna() | joined[DAY].lt(joined.effective_to))
    )
    current = joined.loc[known, KEY + ["industry_id"]]
    require(not current.duplicated(KEY).any(), "Overlapping known industry intervals")
    return data.drop(columns="classification").merge(
        current, on=KEY, how="left", validate="1:1"
    )


def calendar():
    events = daily("trade_calendar", ["exchange"], WARM)
    sessions = pd.DatetimeIndex(sorted(events[DAY].unique()))
    for exchange in ["XSHG", "XSHE"]:
        require(
            sessions.equals(
                pd.DatetimeIndex(events.loc[events.exchange.eq(exchange), DAY].sort_values())
            ),
            "Calendar disagreement",
        )
    require(sessions[0] < START and sessions[-1] == END, "Session boundary")
    return sessions


def closing_limits(market, sessions):
    active = (
        market.paused.eq(False)
        & market.volume.gt(0)
        & market.limit_up.between(0, 99999, inclusive="neither")
    )
    sealed = (market.close - market.limit_up).abs().le(0.005001)
    limits = market.loc[active & sealed, KEY + ["open", "limit_up"]].copy()
    limits["session"] = sessions.get_indexer(limits[DAY])
    require(limits.session.ge(0).all(), "Unknown market session")
    limits = limits.sort_values([ID, DAY])
    # Two consecutive closes suffice. A suspension or any intervening session breaks the chain.
    limits["high_board"] = limits.groupby(ID).session.diff().eq(1)
    return limits.loc[limits[DAY].ge(START)].drop(columns="session").reset_index(drop=True)


def opening_gaps(candidates, market, sessions):
    """D+1 opening information only. No D+1 volume, close, limit status or execution outcome."""
    next_session = pd.Series(sessions, index=sessions).shift(-1)
    expected = candidates[DAY].map(next_session)
    valid = expected.le(END) & candidates.next1_date.eq(expected)
    openings = market[KEY + ["open", "pre_close", "paused"]].rename(columns={DAY: "next1_date"})
    x = candidates.merge(openings, on=["next1_date", ID], how="left", validate="many_to_one")
    valid &= (
        x.paused.eq(False)
        & x.open.gt(0)
        & x.pre_close.gt(0)
        & np.isfinite(x.open)
        & np.isfinite(x.pre_close)
    )
    x["gap"] = (x.open / x.pre_close.where(valid) - 1).where(valid)
    return x[KEY + ["gap"]]


def minute_proxy(bars, limits):
    """First sealed one-minute close on the two 120-minute trading sessions."""
    group = bars.copy()
    start = group[DAY].dt.tz_localize("Asia/Shanghai")
    t = group.bar_time - start
    minute = t.dt.total_seconds() / 60
    before_close = group.event_available_at.ge(group.bar_time) & group.event_available_at.le(
        start + pd.Timedelta(hours=15)
    )
    regular = minute.between(570, 689) | minute.between(780, 899)
    keep = (
        regular
        & before_close
        & minute.mod(1).eq(0)
        & group.close.gt(0)
        & np.isfinite(group.close)
    )
    group["slot"] = np.where(minute.lt(780), minute - 570, minute - 660)
    group = group.loc[keep].merge(
        limits[KEY + ["open", "limit_up"]], on=KEY, how="inner", validate="many_to_one"
    )
    # A 240-bar count alone cannot establish completeness when timestamps repeat.
    valid = group.groupby(KEY).slot.agg(["size", "nunique"])
    sealed = group.close.sub(group.limit_up).abs().le(0.005001)
    opening = group.slot.eq(0) & group.open.sub(group.limit_up).abs().le(0.005001)
    group["elapsed"] = (group.slot + 1).mask(opening, 0).where(sealed)
    first = (
        group.groupby(KEY).elapsed.min().where(valid["size"].eq(240) & valid["nunique"].eq(240))
    )
    return first.rename(FIRST).reset_index(), {
        "regular_rows": len(group),
        "outside_regular_slots": int((~regular).sum()),
        "unavailable_at_close": int((~before_close).sum()),
        "incomplete_grids": int((valid["size"].ne(240) | valid["nunique"].ne(240)).sum()),
    }


def minute_history(limits):
    counts = {
        k: 0
        for k in [
            "regular_rows",
            "outside_regular_slots",
            "unavailable_at_close",
            "incomplete_grids",
            "absent_sessions",
        ]
    }
    rows = []
    for _, selection in limits.groupby(limits[DAY].dt.to_period("M")):
        dates = selection[DAY].sort_values().unique()
        first, last = pd.Timestamp(dates[0]), pd.Timestamp(dates[-1])
        stamp = "20130104-20211231" if first.year < 2022 else "20220104-20260724"
        base = MINUTES / f"amazingdata-cn-a-close-limit-min1-{stamp}-v1" / "minute_bars"
        files = [
            base / f"trade_date={pd.Timestamp(day).date()}" / "part.parquet" for day in dates
        ]
        files = [f for f in files if f.is_file()]
        counts["absent_sessions"] += len(dates) - len(files)
        if not files:
            continue
        close = (last.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=15)).tz_convert("UTC")
        data = read(
            files,
            ["trade_date", ID, "bar_time", "event_available_at", "close"],
            [
                ("trade_date", ">=", first.date()),
                ("trade_date", "<=", last.date()),
                ("bar_time", "<=", close),
                ("event_available_at", "<=", close),
            ],
        ).rename(columns={"trade_date": DAY})
        data[DAY] = data[DAY].astype("datetime64[ns]")
        result, audit = minute_proxy(data, selection)
        rows.append(result)
        for k, v in audit.items():
            counts[k] += v
    return pd.concat(rows, ignore_index=True), counts


def rank_and_assist(limits):
    """All active limit-up closes, regardless of the first-board filter."""
    z = limits.copy()
    group = z.groupby(SECTOR)
    unknown = z.industry_id.isna()
    missing_on_day = unknown.groupby(z[DAY]).transform("any")
    all_known = (~missing_on_day) & group[FIRST].transform("count").eq(
        group[ID].transform("size")
    )
    z[RANK] = group[FIRST].rank(method="average", pct=True).where(all_known)
    others = group.high_board.transform("sum") - z.high_board.astype(int)
    unknown_high = (unknown & z.high_board).groupby(z[DAY]).transform("any")
    z[HIGH] = others.gt(0).astype(float).where(~unknown & (~unknown_high | others.gt(0)))
    return z


def sector_gaps(data):
    """The reference contains the stock itself and every valid D+1 opening in its cohort."""
    peers = data.groupby(SECTOR).gap
    missing = (data.industry_id.isna() & data.gap.notna()).groupby(data[DAY]).transform("any")
    return (data.gap - peers.transform("mean")).where(peers.transform("count").ge(2) & ~missing)


def event_audit(limits):
    # A delayed event record is never used as a predictor, even on a missing minute grid.
    x = daily(
        "daily_limit_events",
        [ID, "available_at", "first_limit_time_seconds", "first_limit_minutes_from_open"],
        extra=[("available_at", "<=", END.date()), ("limit_type", "=", "up")],
    )
    sec = x.first_limit_time_seconds
    wall = ((sec - 34200) / 60).clip(lower=0)
    known = x.available_at.le(x[DAY])
    x["trading_minute"] = (wall - 90 * sec.ge(46800)).clip(lower=0, upper=240)
    both = (
        limits[KEY + [FIRST]]
        .merge(x[KEY + ["trading_minute"]], on=KEY, validate="1:1")
        .dropna()
    )
    delta = both[FIRST] - both.trading_minute
    return {
        "events_available_by_cutoff": len(x),
        "events_available_by_D": int(known.sum()),
        "events_after_D": int((~known).sum()),
        "raw_minutes_over_240": int(x.first_limit_minutes_from_open.gt(240).sum()),
        "wall_clock_formula_matches": int(
            np.isclose(wall, x.first_limit_minutes_from_open).sum()
        ),
        "after_close_seconds": int(sec.gt(54000).sum()),
        "comparison_rows": len(both),
        "median_absolute_trading_minutes_difference": float(delta.abs().median())
        if len(delta)
        else None,
        "within_one_minute_share": float(delta.abs().le(1).mean()) if len(delta) else None,
        "usage": "Timing cross-check only on events visible by development end. Late event stamps never enter the signal.",
    }


def build():
    sessions = calendar()
    panel = candidates()
    market = daily(
        "daily_raw", [ID, "open", "pre_close", "close", "limit_up", "volume", "paused"], WARM
    )
    require(not market.duplicated(KEY).any(), "Duplicate daily keys")
    limits = assign_sector(closing_limits(market, sessions), memberships())
    opening = opening_gaps(panel, market, sessions)
    del market
    times, minute = minute_history(limits)
    limits = rank_and_assist(limits.merge(times, on=KEY, how="left", validate="1:1"))
    full = panel.merge(limits, on=KEY, how="left", validate="1:1").merge(
        opening, on=KEY, how="left", validate="1:1"
    )
    full[EXCESS] = sector_gaps(full)
    output = full[KEY + FIELDS].copy()
    require(
        len(output) == len(panel) and output[KEY].equals(panel[KEY]), "Changed development keys"
    )
    require(not np.isinf(output[FIELDS].to_numpy()).any(), "Infinite output")
    incomplete = limits[limits[FIRST].isna()]
    audit = {
        "development": [str(START.date()), str(END.date())],
        "warmup_start": str(WARM.date()),
        "rows": len(output),
        "days": int(output[DAY].nunique()),
        "candidate_population": "All unfiltered first-board candidate keys in the native Ten panel.",
        "feature_source": "Unadjusted daily prices, exchange sessions and historical industry memberships from the v7 snapshot. Intraday snapshots contain minute bars for closing limit-ups.",
        "industry": "SW L1 legacy before 2021-12-13 and V2021 from that session. known_at <= D and effective_from <= D < effective_to. Open intervals are right-censored at development end.",
        "point_in_time_limit": "Event-availability reconstruction in a later vendor snapshot. Original publication vintages and subsequent revisions cannot be independently verified.",
        "clock": "First three columns at D close. Industry gap excess only after the D+1 opening auction. No subsequent labels or observations beyond the development cutoff.",
        "definitions": {
            FIRST: "Minute proxy, not an exact exchange seal timestamp. First close within half a tick of the upper limit on a complete 240-minute grid. Elapsed trading minutes exclude lunch. Zero when both opening price and first minute close are at the limit.",
            RANK: "Ascending average percentile within all active market closes at the upper limit in this D industry. Includes the stock. Missing when any industry member lacks a proxy or the day has an unresolved industry.",
            HIGH: "Other security in the same D industry closing at the limit in both adjacent exchange sessions. Unknown negatives withheld when a consecutive-limit name lacks membership.",
            EXCESS: "D+1 open / D+1 pre-close minus one, less its D industry first-board cohort mean, including itself. At least two known finite positive openings and reference prices with trading not suspended. No daily volume, execution or gap filter. Unknown membership prevents ambiguous averages.",
        },
        "daily_limit_events": event_audit(limits),
        "minutes": {
            **minute,
            "market_limit_closes": len(limits),
            "missing_minute_proxies": len(incomplete),
            "complete_market_timing": len(incomplete) == 0,
            "sessions_with_incomplete_timing": int(incomplete[DAY].nunique()),
            "known_industry_groups": int(limits.groupby(SECTOR).ngroups),
            "fully_rankable_groups": int(limits[limits[RANK].notna()].groupby(SECTOR).ngroups),
            "complete_peer_group_indicator": "ind_seal_time_rank is finite only for complete groups with identifiable industry membership.",
        },
        "industry_missing_market": int(limits.industry_id.isna().sum()),
        "industry_missing_candidates": int(full.industry_id.isna().sum()),
        "candidate_limit_keys_missing": int(full.limit_up.isna().sum()),
        "high_board_market_rows": int(limits.high_board.sum()),
        "observed_auction_gaps": int(full.gap.notna().sum()),
        "no_bounded_next_session": int(full.next1_date.isna().sum()),
        "annual_coverage": {
            str(year): {
                "rows": len(group),
                **{col: int(group[col].notna().sum()) for col in FIELDS},
            }
            for year, group in output.groupby(output[DAY].dt.year)
        },
        "coverage": {
            k: {"count": int(output[k].notna().sum()), "share": float(output[k].notna().mean())}
            for k in FIELDS
        },
    }
    return output, audit


def main():
    result, audit = build()
    output = OUT / "private/sector.parquet"
    result.to_parquet(output, index=False)
    audit["sha256"] = sha256(output.read_bytes()).hexdigest()
    (OUT / "sector_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(audit["rows"], audit["coverage"], audit["minutes"])


if __name__ == "__main__":
    main()
