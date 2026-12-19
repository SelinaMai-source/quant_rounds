"""Standalone five-session long-only book. Inputs are already direction-adjusted.

A signal fixes the target names at the close. Fillability uses only the next
opening print, limits and suspension status. The daily close enters the book
only after the opening orders have been processed.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from core.paths import SNAPSHOT_RELATIVE, stock_path

FIRST = pd.Timestamp("2018-01-02")
LAST = pd.Timestamp("2026-07-24")
PERTURB_AFTER = pd.Timestamp("2024-12-31")
DESIGN = "SLEEVE_B_ONLY"
SCENARIOS = ("S0", "S1", "S2", "S3", "S4", "S5")
CONTROLS = ("SHUFFLE", "ALLNAN")
COUNT = 13
SIZE = 40
INTERVAL = 5
CAPITAL = 300_000.0
SEED = 42042
FEE = 0.001
HALF_TICK = 0.005
ID = "instrument_id"
DAY = "trade_date"
KEYS = [DAY, ID]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


@dataclass
class Market:
    dates: pd.DatetimeIndex
    symbols: pd.Index
    opening: np.ndarray
    closing: np.ndarray
    adj: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    paused: np.ndarray
    eligible: np.ndarray
    delisted: np.ndarray


def _reference(root, table, fields, clocks):
    return pq.read_table(
        sorted((root / table).glob("*.parquet")),
        columns=fields,
        filters=[(c, "<=", LAST.date()) for c in clocks],
        partitioning=None,
    ).to_pandas(date_as_object=False)


def _year(root, name, year, fields):
    start = max(FIRST, pd.Timestamp(year, 1, 1))
    end = min(LAST, pd.Timestamp(year, 12, 31))
    base = root / name / f"year={year}"
    if name == "trade_calendar":
        files = sorted(base.glob("*.parquet"))
    else:
        files = []
        for month in range(start.month, end.month + 1):
            paths = sorted((base / f"month={month:02d}").glob("*.parquet"))
            check(bool(paths), f"Missing {name} partition for {year}-{month:02d}")
            files.extend(paths)
    table = pq.read_table(
        files,
        columns=[DAY, *fields],
        partitioning=None,
        filters=[(DAY, ">=", start.date()), (DAY, "<=", end.date())],
    )
    data = table.to_pandas(date_as_object=False)
    data[DAY] = data[DAY].astype("datetime64[ns]")
    return data


def state_mask(dates, symbols, events):
    """Use only notices effective and known at the close. Do not look ahead to restoration."""
    flags = np.zeros((len(dates), len(symbols)), dtype=bool)
    events = events.copy()
    events["usable"] = events[["known_at", "effective_from"]].max(axis=1)
    events["flag"] = events.state_code.ne(1) | events.name.fillna("").str.contains(
        "ST|退", case=False
    )
    # Forward transitions in event time never require a future cancellation date.
    latest = {}
    for e in events.sort_values(["usable", "effective_from"], kind="stable").itertuples():
        if e.instrument_id in symbols:
            if e.instrument_id in latest and e.effective_from < latest[e.instrument_id]:
                continue
            latest[e.instrument_id] = e.effective_from
            begin = int(dates.searchsorted(pd.Timestamp(e.usable)))
            flags[begin:, symbols.get_loc(e.instrument_id)] = bool(e.flag)
    return flags


def load_market():
    """Point-in-time rows from daily market, calendar, share status and adjustment tables."""
    root = stock_path(SNAPSHOT_RELATIVE)
    years = range(FIRST.year, LAST.year + 1)
    calendar = pd.concat([_year(root, "trade_calendar", y, ["exchange"]) for y in years])
    dates = pd.DatetimeIndex(
        calendar.loc[calendar.exchange.isin(["XSHE", "XSHG"]), DAY].unique()
    ).sort_values()
    check(
        len(dates) == 2076 and dates[0] == FIRST and dates[-1] == LAST,
        "Market calendar changed",
    )
    stocks = _reference(root, "instruments", [ID, "asset_type", "list_date"], ["list_date"])
    stocks = (
        stocks.loc[stocks.asset_type.eq("stock")]
        .set_index(ID, verify_integrity=True)
        .sort_index()
    )
    symbols = stocks.index
    anniversary = (stocks.list_date + pd.DateOffset(years=1)).to_numpy(dtype="datetime64[ns]")
    # Never reduce the historical universe to names that survive until the end.
    # This index is consulted only after the effective delisting date is reached.
    exits = _reference(root, "instruments", [ID, "delist_date"], ["delist_date"])
    delisted = np.full(len(symbols), len(dates), dtype=np.int64)
    for row in exits.itertuples():
        if row.instrument_id in symbols:
            delisted[symbols.get_loc(row.instrument_id)] = dates.searchsorted(
                pd.Timestamp(row.delist_date)
            )
    events = _reference(
        root,
        "special_treatment",
        [ID, "name", "state_code", "effective_from", "known_at"],
        ["effective_from", "known_at"],
    )
    restricted = state_mask(dates, symbols, events)
    shape = (len(dates), len(symbols))
    opening, closing, adjustment, upper, lower = [np.full(shape, np.nan) for _ in range(5)]
    paused = np.ones(shape, dtype=bool)
    eligible = np.zeros(shape, dtype=bool)
    for year in years:
        raw = _year(
            root,
            "daily_raw",
            year,
            [
                ID,
                "open",
                "close",
                "high",
                "low",
                "volume",
                "amount",
                "paused",
                "limit_up",
                "limit_down",
            ],
        )
        adjustment_rows = _year(root, "daily_post_adjusted", year, [ID, "adjustment_factor"])
        day = raw.merge(adjustment_rows, on=KEYS, how="left", validate="one_to_one")
        row = dates.get_indexer(day.trade_date)
        col = symbols.get_indexer(day.instrument_id)
        check((row >= 0).all() and (col >= 0).all(), "Unmapped market key")
        for matrix, field in [
            (opening, "open"),
            (closing, "close"),
            (adjustment, "adjustment_factor"),
            (upper, "limit_up"),
            (lower, "limit_down"),
        ]:
            matrix[row, col] = day[field].to_numpy(dtype=float)
        paused[row, col] = ~day.paused.eq(False).to_numpy()
        flat = (day.high - day.low).abs().lt(HALF_TICK)
        pinned = (day.limit_up.gt(0) & (day.high - day.limit_up).abs().le(HALF_TICK)) | (
            day.limit_down.gt(0) & (day.low - day.limit_down).abs().le(HALF_TICK)
        )
        good = (
            day.volume.gt(0)
            & day.amount.gt(0)
            & day.close.gt(0)
            & day.open.gt(0)
            & day.low.gt(0)
            & day.high.ge(day.low)
            & ~(flat & pinned)
        )
        eligible[row, col] = (
            good.to_numpy()
            & ~paused[row, col]
            & ~restricted[row, col]
            & (dates.values[row] >= anniversary[col])
            & (row < delisted[col])
        )
    return Market(
        dates, symbols, opening, closing, adjustment, upper, lower, paused, eligible, delisted
    )


def choose(values, names):
    """Only common finite rows enter every percentile denominator."""
    ok = np.isfinite(values).all(axis=1)
    if not ok.any():
        return np.empty(0, dtype=int)
    x = pd.DataFrame(values[ok])
    score = x.rank(axis=0, pct=True, method="average").mean(axis=1).to_numpy()
    order = np.lexsort((np.asarray(names)[ok], -score))
    return np.flatnonzero(ok)[order[:SIZE]]


def plans(market, factors, mode="S0"):
    """Map next open index to a fixed, ordered set of target identifiers."""
    check(mode in {"S0", "SHUFFLE", "ALLNAN"}, "Unknown selection control")
    check(
        isinstance(factors.index, pd.MultiIndex) and factors.index.names == ["signal_date", ID],
        "Unexpected factor key contract",
    )
    check(
        factors.columns.is_unique and factors.shape[1] == COUNT,
        "Expected the complete frozen factor set",
    )
    dates = factors.index.get_level_values(0)
    check(
        isinstance(dates, pd.DatetimeIndex)
        and dates.is_monotonic_increasing
        and dates.tz is None,
        "Expected ascending local factor dates",
    )
    rng = np.random.default_rng(SEED)
    result = {}
    audit = Counter()
    for t in range(0, len(market.dates) - 1, INTERVAL):
        date = market.dates[t]
        ids = np.flatnonzero(market.eligible[t])
        lo, hi = dates.searchsorted(date, side="left"), dates.searchsorted(date, side="right")
        check(hi > lo, "Missing factor date")
        subset = factors.iloc[lo:hi]
        symbols = subset.index.get_level_values(1)
        check(symbols.is_unique, "Repeated daily factor key")
        take = symbols.get_indexer(market.symbols[ids])
        x = np.full((len(ids), COUNT), np.nan)
        known = take >= 0
        x[known] = subset.to_numpy(dtype=float, copy=False)[take[known]]
        if mode == "ALLNAN":
            x.fill(np.nan)
        elif mode == "SHUFFLE":
            x = x[rng.permutation(len(x))]
        selected = choose(x, market.symbols[ids])
        result[t + 1] = tuple(int(i) for i in ids[selected])
        audit["signals"] += 1
        audit["eligible"] += len(ids)
        audit["absent_keys"] += int((~known).sum())
        audit["complete"] += int(np.isfinite(x).all(axis=1).sum())
        audit["selected"] += len(selected)
        audit["unfilled_slots"] += SIZE - len(selected)
    return result, dict(audit)


@dataclass
class Position:
    units: float
    paid: float
    mark: float
    pending: float = 0.0


def _positive(x):
    return math.isfinite(x) and x > 0


def price(market, t, j):
    raw = market.opening[t, j]
    factor = market.adj[t, j]
    if market.paused[t, j] or not _positive(raw) or not _positive(factor):
        return math.nan
    return raw * factor


def _buy_ratio(market, t, j, scenario):
    opening = market.opening[t, j]
    limit = market.upper[t, j]
    if _positive(limit) and opening >= limit - HALF_TICK - 1e-6:
        return 0.0, "limit_up_buys"
    # Frozen stress uses the immediately preceding actual close, including
    # ex-date gaps. No intraday volume, high, low or closing price is consulted.
    prior = market.closing[t - 1, j]
    check(_positive(prior), "Missing prior close for selected name")
    if scenario == "S4" and opening >= prior * 1.07:
        return 0.5, "half_gap_buys"
    if scenario == "S5" and opening >= prior * 1.09:
        return 0.0, "skipped_gap_buys"
    return 1.0, None


def simulate(market, orders, scenario):
    """Net target changes. Carry blocked reductions forward, never backfill a rejected buy."""
    check(scenario in SCENARIOS, "Unknown execution scenario")
    buy_fee = FEE + {"S1": 0.001, "S2": 0.002}.get(scenario, 0.0)
    cash = CAPITAL
    positions = {}
    counters = Counter()
    realized = 0.0
    fees = 0.0
    write_off = 0.0
    purchases = 0.0
    proceeds = 0.0
    records = []
    levels = []
    low_cash = CAPITAL
    max_error = 0.0
    max_names = 0
    for t, date in enumerate(market.dates):
        # An announced delisting never disqualifies an earlier signal. No
        # recovery price is invented when an existing position disappears.
        for j in list(positions):
            if t >= market.delisted[j] and not _positive(price(market, t, j)):
                p = positions.pop(j)
                write_off += p.units * p.mark
                realized -= p.paid
                records.append((date, -1.0))
                counters["delisting_writeoffs"] += 1

        target = orders.get(t)
        budget = 0.0
        if target is not None:
            check(
                t > 0 and len(target) <= SIZE and len(set(target)) == len(target),
                "Invalid rebalance",
            )
            value = cash
            for j, p in positions.items():
                quote = price(market, t, j)
                value += p.units * (quote if _positive(quote) else p.mark)
            budget = value / SIZE
            for j, p in positions.items():
                quote = price(market, t, j)
                if j not in target:
                    p.pending = p.units
                elif _positive(quote):
                    p.pending = max(0.0, p.units - budget / quote)
                else:
                    p.pending = 0.0

        for j in list(positions):
            p = positions[j]
            if p.pending <= 0:
                continue
            quote = price(market, t, j)
            if not _positive(quote):
                counters["deferred_unavailable_sells"] += 1
                continue
            floor = market.lower[t, j]
            if _positive(floor) and market.opening[t, j] <= floor + HALF_TICK + 1e-6:
                counters["deferred_limit_down_sells"] += 1
                continue
            units = min(p.units, p.pending)
            basis = p.paid * (units / p.units)
            gross = units * quote
            if not _positive(floor) or floor >= 99999:
                counters["sold_missing_or_exempt_floor"] += 1
            net = gross * (1 - FEE)
            fees += gross * FEE
            proceeds += net
            cash += net
            realized += net - basis
            records.append((date, net / basis - 1.0))
            if units >= p.units:
                del positions[j]
            else:
                p.units -= units
                p.paid -= basis
                p.pending = 0.0
                counters["partial_sale_fills"] += 1

        if target is not None:
            buys = []
            for j in target:
                quote = price(market, t, j)
                if not _positive(quote) or t >= market.delisted[j]:
                    counters["unavailable_buys"] += 1
                    continue
                have = positions[j].units * quote if j in positions else 0.0
                increment = budget - have
                if increment <= 1e-8:
                    continue
                ratio, reason = _buy_ratio(market, t, j, scenario)
                if reason:
                    counters[reason] += 1
                if ratio > 0:
                    buys.append((j, quote, increment * ratio))
            needed = math.fsum(x[2] for x in buys) * (1 + buy_fee)
            scale = min(1.0, cash / needed) if needed > 0 else 0.0
            if needed > cash + 1e-8:
                counters["cash_scaled_rebalances"] += 1
            for j, quote, desired in buys:
                gross = desired * scale
                if gross <= 1e-8:
                    continue
                if not _positive(market.upper[t, j]) or market.upper[t, j] >= 99999:
                    counters["bought_missing_or_exempt_cap"] += 1
                spent = gross * (1 + buy_fee)
                p = positions.setdefault(j, Position(0.0, 0.0, quote))
                p.units += gross / quote
                p.paid += spent
                cash -= spent
                fees += gross * buy_fee
                purchases += spent
                counters["purchase_fills"] += 1
            check(cash >= -1e-6, "Negative free capital")
            cash = max(cash, 0.0)

        marked = 0.0
        unrealized = 0.0
        for j, p in positions.items():
            close = market.closing[t, j]
            factor = market.adj[t, j]
            if not market.paused[t, j] and _positive(close) and _positive(factor):
                p.mark = close * factor
            else:
                counters["stale_position_days"] += 1
            amount = p.units * p.mark
            marked += amount
            unrealized += amount - p.paid
        total = cash + marked
        error = max(
            abs(total - (CAPITAL + realized + unrealized)),
            abs(cash - (CAPITAL + proceeds - purchases)),
        )
        max_error = max(error, max_error)
        check(
            _positive(total) and error <= max(1e-5, 1e-10 * total), "Unbalanced capital ledger"
        )
        low_cash = min(low_cash, cash)
        max_names = max(max_names, len(positions))
        levels.append((date, total))
    nav = pd.DataFrame(levels, columns=["trade_date", "total_asset"])
    trades = pd.DataFrame(records, columns=["actual_exit_date", "ret"]).astype(
        {"actual_exit_date": "datetime64[ns]", "ret": "float64"}
    )
    last = len(market.dates) - 1
    blocked = [j for j, p in positions.items() if p.pending > 0]
    stale = [
        j
        for j in positions
        if market.paused[last, j]
        or not _positive(market.closing[last, j])
        or not _positive(market.adj[last, j])
    ]
    details = {
        "completed_trades": len(trades),
        "terminal_positions": len(positions),
        "terminal_market_value": float(marked),
        "terminal_cash": float(cash),
        "terminal_unrealized_pnl": float(unrealized),
        "terminal_deferred_sells": len(blocked),
        "terminal_deferred_market_value": float(
            sum(positions[j].pending * positions[j].mark for j in blocked)
        ),
        "terminal_stale_names": len(stale),
        "terminal_stale_market_value": float(
            sum(positions[j].units * positions[j].mark for j in stale)
        ),
        "delisting_writeoffs": int(counters["delisting_writeoffs"]),
        "delisting_mark_lost": float(write_off),
        "stale_position_days": int(counters["stale_position_days"]),
        "max_names": max_names,
        "fees": float(fees),
        "net_pnl": float(total - CAPITAL),
        "same_fill_pnl_before_fees": float(total - CAPITAL + fees),
        "buy_notional": float(purchases / (1 + buy_fee)),
        "sell_notional": float(proceeds / (1 - FEE)),
        "bought_missing_or_exempt_cap": int(counters["bought_missing_or_exempt_cap"]),
        "sold_missing_or_exempt_floor": int(counters["sold_missing_or_exempt_floor"]),
        "buy_bps": round(buy_fee * 10000),
        "sell_bps": 10,
        "minimum_cash": float(low_cash),
        "accounting_max_abs_error": float(max_error),
        "final_asset": float(total),
        "events": dict(counters),
    }
    return nav, trades, details


def audit_future(market, factors, original, base_nav, cut=PERTURB_AFTER):
    # Change the entire later segment before the selector sees any row.
    altered = factors.copy()
    altered.loc[altered.index.get_level_values(0) > cut] *= -1
    changed, _ = plans(market, altered)
    # Compare by decision date, including a decision awaiting a next-day fill.
    prefix = [i for i in original if market.dates[i - 1] <= cut]
    suffix = [i for i in original if market.dates[i - 1] > cut]
    check(
        set(changed) == set(original) and prefix and suffix, "Incomplete perturbation periods"
    )
    check(
        all(changed[i] == original[i] for i in prefix),
        "Earlier selection affected by later values",
    )
    different = sum(changed[i] != original[i] for i in suffix)
    check(different > 0, "No effective future perturbation")
    alt, _, _ = simulate(market, changed, "S0")
    mask = base_nav.trade_date.le(cut)
    pd.testing.assert_frame_equal(base_nav.loc[mask], alt.loc[mask], check_exact=True)
    return {
        "cut": str(cut.date()),
        "prior_orders_checked": len(prefix),
        "later_order_dates_changed": different,
        "identical_nav_days": int(mask.sum()),
        "passed": True,
    }


def run(factors, out: Path):
    """Write account-only ledgers. Never serialize signals or security identifiers."""
    market = load_market()
    check(
        isinstance(factors.index, pd.MultiIndex) and factors.index.names == ["signal_date", ID],
        "Unexpected key names",
    )
    check(
        pd.DatetimeIndex(factors.index.get_level_values(0).unique()).equals(market.dates),
        "Full factor calendar required",
    )
    destination = Path(out) / "private" / "accounts" / DESIGN
    orders, selection = plans(market, factors)
    check(selection["selected"] > 0, "No eligible complete portfolios")
    diagnostics = {
        "code": DESIGN,
        "first_date": str(market.dates[0].date()),
        "last_date": str(market.dates[-1].date()),
        "calendar_days": len(market.dates),
        "initial_capital": CAPITAL,
        "selection": selection,
        "factor_count": COUNT,
        "shuffle_seed": SEED,
        "scenarios": {},
        "method": "Every fifth market close, equal mean percentage ranks on complete eligible rows, up to 40 names. Ties resolve by identifier. Opening targets are 1/40 of pre-trade equity. No replacements or redistribution of skipped slots.",
        "execution": "Opening adjusted units, pro-rata cash cap after net sells. Blocked reductions retry at later opens until a rebalance supersedes them. Opening upper limit blocks all buys, so S3 duplicates S0. S4 and S5 apply to incremental buys only.",
        "costs": "Ten basis points per side. S1/S2 add 10/20 bp to purchases. Each reduction counts as one realization on average cost after fees.",
        "marks": "Continuous adjusted units approximate total return including capital events. Suspended or missing marks retain their latest unit price. A non-trading delisting writes down to zero with no assumed recovery. Terminal positions remain marked.",
        "limitations": "The account assumes fractional notional execution without lot rounding or minimum commission. It does not model order queues, capacity, exact corporate-action cash timing or settlement. Opening fill and gap stress use the same opening print.",
    }
    for scenario in (*SCENARIOS, *CONTROLS):
        selected = orders
        if scenario in CONTROLS:
            selected, audit = plans(market, factors, scenario)
            diagnostics[scenario.lower() + "_selection"] = audit
        nav, trades, detail = simulate(
            market, selected, scenario if scenario in SCENARIOS else "S0"
        )
        if scenario == "S0":
            base_nav = nav
            base_trades = trades
            diagnostics["future"] = audit_future(market, factors, orders, base_nav)
        elif scenario == "S3":
            pd.testing.assert_frame_equal(nav, base_nav, check_exact=True)
            pd.testing.assert_frame_equal(trades, base_trades, check_exact=True)
        elif scenario == "ALLNAN":
            check(trades.empty and nav.total_asset.eq(CAPITAL).all(), "Missing signals traded")
        folder = destination / scenario
        folder.mkdir(parents=True, exist_ok=True)
        for kind, data in [("nav", nav), ("trades", trades)]:
            path = folder / (kind + ".parquet")
            data.to_parquet(path, index=False)
            detail[kind + "_sha256"] = sha256(path.read_bytes()).hexdigest()
        diagnostics["scenarios"][scenario] = detail
    return diagnostics
