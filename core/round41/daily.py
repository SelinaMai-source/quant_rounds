"""Development-only daily features. Read date-bounded prices and candidate keys only."""

from __future__ import annotations

import json
from collections import Counter
from hashlib import sha256

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from core.paths import RESULT_ROOT, SNAPSHOT_RELATIVE, stock_path
from core.round7.contract import TEN_PANEL

OUT = RESULT_ROOT / "round41"
WARM = pd.Timestamp("2017-01-01")
START, END = pd.Timestamp("2018-01-02"), pd.Timestamp("2023-12-29")
KEY = ["trade_date", "instrument_id"]
RAW = ["open", "high", "low", "close", "pre_close", "limit_up", "paused", "volume", "amount"]
ADJ = ["adjustment_factor", "close_post"]
FEATURES = [
    "fb_close_to_vwap",
    "chip_overhang_60d",
    "pre_limit_vcp_ratio",
    "hist_limit_premium_120d",
]
HALF_TICK = 0.00500001


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _source(name, columns):
    # Explicit partition allowlist in addition to the Arrow predicate.
    root = stock_path(SNAPSHOT_RELATIVE) / name
    files = []
    for year in range(WARM.year, END.year + 1):
        parts = sorted((root / f"year={year}").rglob("*.parquet"))
        _require(parts, f"Missing {name} partition")
        files.extend(parts)
    frame = pq.read_table(
        files,
        columns=columns,
        use_threads=False,
        filters=[("trade_date", ">=", WARM.date()), ("trade_date", "<=", END.date())],
    ).to_pandas(date_as_object=False)
    frame["trade_date"] = frame.trade_date.astype("datetime64[ns]")
    _require(frame.trade_date.between(WARM, END).all(), "Outside permitted source window")
    return frame


def read_inputs():
    keys = pq.read_table(
        TEN_PANEL / "candidate_panel.parquet",
        columns=KEY,
        filters=[("trade_date", ">=", START), ("trade_date", "<=", END)],
    ).to_pandas()
    _require(set(keys.instrument_id.str.split(".").str[-1]) <= {"XSHG", "XSHE"}, "Exchange")
    calendar = _source("trade_calendar", ["trade_date", "exchange"])
    sh = pd.DatetimeIndex(
        calendar.loc[calendar.exchange.eq("XSHG"), "trade_date"]
    ).sort_values()
    sz = pd.DatetimeIndex(
        calendar.loc[calendar.exchange.eq("XSHE"), "trade_date"]
    ).sort_values()
    _require(sh.equals(sz), "Exchange calendars disagree")
    raw = _source("daily_raw", KEY + RAW)
    adj = _source("daily_post_adjusted", KEY + ADJ)
    _require(raw[KEY].equals(adj[KEY]), "Daily raw and adjusted keys differ")
    raw[ADJ] = adj[ADJ]
    # No filtering by orders, realization, tradability, or labels.
    return keys, raw[raw.instrument_id.isin(keys.instrument_id.unique())], sh


def unit_audit(bars):
    positive = bars.paused.eq(False) & bars.volume.gt(0) & bars.amount.gt(0)
    vwap = bars.amount / bars.volume.where(positive)
    low, high = bars.low - HALF_TICK, bars.high + HALF_TICK
    inside = vwap.between(low, high)
    _require(inside.sum() > 0.99 * positive.sum(), "Unexpected amount or volume units")
    check = bars.adjustment_factor.gt(0) & np.isclose(
        bars.close * bars.adjustment_factor, bars.close_post, rtol=1e-7, atol=1e-6
    )
    return {
        "universe": "All available bar rows for candidate names, including warm-up",
        "rows": len(bars),
        "paused": int(bars.paused.eq(True).sum()),
        "paused_nonzero_volume_or_amount": int(
            (bars.paused.eq(True) & (bars.volume.gt(0) | bars.amount.gt(0))).sum()
        ),
        "traded_positive_amount_and_volume": int(positive.sum()),
        "amount_per_share_in_low_high_half_tick": int(inside.sum()),
        "amount_per_share_times_100_in_low_high_half_tick": int(
            (vwap * 100).between(low, high).sum()
        ),
        "amount_per_share_div_100_in_low_high_half_tick": int(
            (vwap / 100).between(low, high).sum()
        ),
        "invalid_or_missing_adjusted_close_identity": int((~check).sum()),
    }


def _window(raw, loc):
    """Each row has 121 exchange dates, D-120 to D. Index zero denotes a missing bar."""
    op, hi, lo, close, prev, limit, paused, vol, amount, adj, post = (
        raw[k][loc] for k in RAW + ADJ
    )
    traded = (paused == 0) & (vol > 0) & (amount > 0)
    valid_adj = (adj > 0) & np.isclose(close * adj, post, rtol=1e-7, atol=1e-6)
    vwap = np.divide(amount, vol, out=np.full_like(amount, np.nan), where=traded)
    valid_vwap = (lo > 0) & (hi >= lo) & (vwap >= lo - HALF_TICK) & (vwap <= hi + HALF_TICK)
    today = traded[:, -1] & (close[:, -1] > 0)
    fb = np.where(today & valid_vwap[:, -1], close[:, -1] / vwap[:, -1] - 1, np.nan)

    # Dated cumulative factors are multiplied at their own date, never rebased
    # to a later price. Cross-check each adjustment against the ex-reference.
    step = (
        valid_adj[:, :-1]
        & valid_adj[:, 1:]
        & (prev[:, 1:] > 0)
        & np.isclose(
            post[:, :-1],
            prev[:, 1:] * adj[:, 1:],
            rtol=0.003,
            atol=0,
        )
    )
    history = np.s_[:, -61:-1]
    usable = ((paused == 1) | (valid_adj & valid_vwap))[history].all(axis=1)
    good_limit = (limit > prev) & (prev > 0)
    allow = today & good_limit[:, -1] & usable & step[:, -60:].all(axis=1)
    weights = np.where(traded[history], amount[history], 0.0)
    cost = vwap[history] * adj[history]
    level = limit[:, -1:] * adj[:, -1:]
    above = (cost > level) & ~np.isclose(cost, level, rtol=1e-12, atol=0)
    gross = weights.sum(axis=1)
    chip = np.divide(
        (weights * above).sum(axis=1),
        gross,
        out=np.full_like(gross, np.nan),
        where=allow & (gross > 0),
    )

    # Each session's ex-rights reference is observable on that session.
    prior = np.s_[:, -21:-1]
    ret = (
        np.divide(
            close[prior],
            prev[prior],
            out=np.full_like(close[prior], np.nan),
            where=traded[prior] & (prev[prior] > 0) & (close[prior] > 0) & step[:, -21:-1],
        )
        - 1
    )
    short = ret[:, -5:].std(axis=1, ddof=1)
    long = ret.std(axis=1, ddof=1)
    ratio = np.divide(short, long, out=np.full_like(long, np.nan), where=long > 0)

    # Event e lies in [D-120,D-1]. Its immediate exchange successor can be D.
    event = (traded & good_limit & (np.abs(close - limit) <= HALF_TICK))[:, :-1]
    known = event & step & traded[:, 1:] & (op[:, 1:] > 0)
    premium = np.divide(
        op[:, 1:], prev[:, 1:], out=np.zeros_like(op[:, 1:]), where=known
    ) - known.astype(float)
    n = known.sum(axis=1)
    mean_premium = np.divide(
        premium.sum(axis=1),
        n,
        out=np.full(len(n), np.nan),
        where=n > 0,
    )
    audit = {
        "missing_current_bars": int((loc[:, -1] == 0).sum()),
        "chip_windows_with_pauses": int((paused[history] == 1).any(axis=1).sum()),
        "chip_windows_missing_bars": int((loc[history] == 0).any(axis=1).sum()),
        "vcp_windows_with_pauses": int((paused[prior] == 1).any(axis=1).sum()),
        "premium_event_instances": int(event.sum()),
        "premium_usable_instances": int(known.sum()),
        "premium_windows_without_usable_event": int((n == 0).sum()),
    }
    return np.column_stack([fb, chip, ratio, mean_premium]), audit


def compute(keys, bars, days):
    _require(
        keys[KEY].notna().all().all()
        and not keys.duplicated(KEY).any()
        and keys.trade_date.between(START, END).all(),
        "Invalid development keys",
    )
    _require(
        days.is_monotonic_increasing
        and days.is_unique
        and days.min() >= WARM
        and days.max() <= END,
        "Invalid market calendar",
    )
    _require(bars.instrument_id.notna().all(), "Missing bar identifier")
    names = pd.Index(bars.instrument_id.unique()).union(keys.instrument_id.unique(), sort=False)
    date_idx, key_idx = days.get_indexer(bars.trade_date), days.get_indexer(keys.trade_date)
    _require(
        (date_idx >= 0).all() and (key_idx >= 120).all(), "Off-calendar bar or short warmup"
    )
    # Missing history stays missing. Never borrow a prior active day's bar for a halt.
    index = np.zeros((len(names), len(days)), dtype=np.int32)
    index[names.get_indexer(bars.instrument_id), date_idx] = np.arange(1, len(bars) + 1)
    _require(np.count_nonzero(index) == len(bars), "Duplicate stock/session")
    raw = {}
    for col in RAW + ADJ:
        x = np.r_[np.nan, bars[col].to_numpy(dtype=float, na_value=np.nan)]
        x[~np.isfinite(x)] = np.nan
        raw[col] = x
    output = keys[KEY].rename(columns={"trade_date": "signal_date"}).copy()
    values = np.empty((len(keys), len(FEATURES)))
    audit = Counter()
    key_names = names.get_indexer(keys.instrument_id)
    for start in range(0, len(keys), 2048):
        block = slice(start, start + 2048)
        loc = index[key_names[block, None], key_idx[block, None] - np.arange(120, -1, -1)]
        values[block], counts = _window(raw, loc)
        audit.update(counts)
    _require(not np.isinf(values).any(), "Nonfinite daily result")
    output[FEATURES] = values
    return output, dict(audit)


def main():
    keys, bars, days = read_inputs()
    units = unit_audit(bars)
    output, windows = compute(keys, bars, days)
    dst = OUT / "private/daily.parquet"
    output.to_parquet(dst, index=False)
    audit = {
        "sources": ["candidate_panel", "daily_raw", "daily_post_adjusted", "trade_calendar"],
        "candidate_columns": KEY,
        "source_window": [str(days.min().date()), str(days.max().date())],
        "signal_window": [str(keys.trade_date.min().date()), str(keys.trade_date.max().date())],
        "calendar": "Identical XSHG and XSHE sessions",
        "sessions_including_warmup": len(days),
        "rows": len(keys),
        "names": keys.instrument_id.nunique(),
        "signal_days": keys.trade_date.nunique(),
        "units": units,
        "window_counts_including_repeated_events": windows,
        "daily_definitions": {
            FEATURES[
                0
            ]: "D close / (CNY amount / volume in shares) - 1. VWAP within low-high plus half tick.",
            FEATURES[
                1
            ]: "D-60..D-1 amount fraction above D limit price. Compare VWAP and upper limit times their own cumulative adjustment factors. Exclude halted amounts even if nonzero. Missing history or invalid active VWAP voids the window.",
            FEATURES[
                2
            ]: "Sample std(close / ex-reference - 1) over D-5..D-1 divided by D-20..D-1. Require full active history and positive denominator.",
            FEATURES[
                3
            ]: "Mean next-session open / ex-reference - 1 after traded limit closes within D-120..D-1. Half-tick tolerance. No delayed opening substitute. At least one usable event. No current event.",
        },
        "quality": "A trade requires unpaused status and positive volume and amount. Daily price continuity requires own-date post-adjusted close identity and adjacent ex-reference agreement within 0.3%. No labels, forward adjustment or imputation.",
        "valid": {k: int(output[k].count()) for k in FEATURES},
        "valid_by_year": {
            str(y): {"keys": len(g), **{k: int(g[k].count()) for k in FEATURES}}
            for y, g in output.groupby(output.signal_date.dt.year)
        },
        "output_sha256": sha256(dst.read_bytes()).hexdigest(),
    }
    (OUT / "daily_audit.json").write_text(json.dumps(audit, allow_nan=False, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
