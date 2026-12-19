"""Ten-session long-only buffer using known close-time ranks and next-opening execution."""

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
from core.round42.sleeve import (
    CAPITAL,
    COUNT,
    DAY,
    FEE,
    FIRST,
    HALF_TICK,
    ID,
    KEYS,
    LAST,
    SCENARIOS,
    Market,
    Position,
    _buy_ratio,
    _positive,
    check,
    price,
    state_mask,
)

CODE = "R43_B1_LONG_DROP5"
INTERVAL = 10
SIZE = 50
DROP = 5
BUFFER = 80
SEED = 43043
DEV_END = pd.Timestamp("2023-12-29")
DEV_CUT = pd.Timestamp("2022-12-30")
FULL_CUT = pd.Timestamp("2024-12-31")
CONTROLS = ("ALLNAN", "SHUFFLE", "FUTURE")


def _reference(root, table, fields, clocks, end):
    data = pq.read_table(
        sorted((root / table).glob("*.parquet")),
        columns=fields,
        filters=[(c, "<=", end.date()) for c in clocks],
        partitioning=None,
    )
    return data.to_pandas(date_as_object=False)


def _year(root, table, fields, y, end):
    lo = max(FIRST, pd.Timestamp(y, 1, 1))
    hi = min(end, pd.Timestamp(y, 12, 31))
    check(lo <= hi, "Outside release window")
    base = root / table / f"year={y}"
    if table == "trade_calendar":
        files = sorted(base.glob("*.parquet"))
    else:
        files = []
        for month in range(lo.month, hi.month + 1):
            part = sorted((base / f"month={month:02d}").glob("*.parquet"))
            check(bool(part), f"Missing {table} partition")
            files.extend(part)
    data = pq.read_table(
        files,
        columns=[DAY, *fields],
        partitioning=None,
        filters=[(DAY, ">=", lo.date()), (DAY, "<=", hi.date())],
    ).to_pandas(date_as_object=False)
    data[DAY] = data[DAY].astype("datetime64[ns]")
    check(data[DAY].between(lo, hi).all(), "Invalid market date")
    return data


def load_market(end):
    """Restrict both partitions and row predicates before any market values are loaded."""
    check(end in (DEV_END, LAST), "Unknown release window")
    root = stock_path(SNAPSHOT_RELATIVE)
    years = range(FIRST.year, end.year + 1)
    calendar = pd.concat([_year(root, "trade_calendar", ["exchange"], y, end) for y in years])
    dates = pd.DatetimeIndex(
        calendar.loc[calendar.exchange.isin(["XSHE", "XSHG"]), DAY].unique()
    ).sort_values()
    check(
        len(dates) == (1457 if end == DEV_END else 2076)
        and dates[0] == FIRST
        and dates[-1] == end,
        "Unexpected trading calendar",
    )
    names = _reference(root, "instruments", [ID, "asset_type", "list_date"], ["list_date"], end)
    names = (
        names.loc[names.asset_type.eq("stock")]
        .set_index(ID, verify_integrity=True)
        .sort_index()
    )
    symbols = names.index
    anniversary = (names.list_date + pd.DateOffset(years=1)).to_numpy(dtype="datetime64[ns]")
    # The delisting index only takes effect on or after its own date.
    departures = _reference(root, "instruments", [ID, "delist_date"], ["delist_date"], end)
    delisted = np.full(len(symbols), len(dates), dtype=np.int64)
    for r in departures.itertuples():
        if r.instrument_id in symbols:
            delisted[symbols.get_loc(r.instrument_id)] = dates.searchsorted(
                pd.Timestamp(r.delist_date)
            )
    events = _reference(
        root,
        "special_treatment",
        [ID, "name", "state_code", "effective_from", "known_at"],
        ["effective_from", "known_at"],
        end,
    )
    flagged = state_mask(dates, symbols, events)
    shape = (len(dates), len(symbols))
    opening, closing, adj, upper, lower = [np.full(shape, np.nan) for _ in range(5)]
    paused = np.ones(shape, dtype=bool)
    eligible = np.zeros(shape, dtype=bool)
    for y in years:
        raw = _year(
            root,
            "daily_raw",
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
            y,
            end,
        )
        adjustment = _year(root, "daily_post_adjusted", [ID, "adjustment_factor"], y, end)
        rows = raw.merge(adjustment, on=KEYS, how="left", validate="one_to_one")
        i = dates.get_indexer(rows[DAY])
        j = symbols.get_indexer(rows[ID])
        check((i >= 0).all() and (j >= 0).all(), "Unmapped market keys")
        for block, col in [
            (opening, "open"),
            (closing, "close"),
            (adj, "adjustment_factor"),
            (upper, "limit_up"),
            (lower, "limit_down"),
        ]:
            block[i, j] = rows[col].to_numpy(dtype=float)
        paused[i, j] = ~rows.paused.eq(False).to_numpy()
        flat = (rows.high - rows.low).abs().lt(HALF_TICK)
        locked = (rows.limit_up.gt(0) & (rows.high - rows.limit_up).abs().le(HALF_TICK)) | (
            rows.limit_down.gt(0) & (rows.low - rows.limit_down).abs().le(HALF_TICK)
        )
        valid = (
            rows.volume.gt(0)
            & rows.amount.gt(0)
            & rows.close.gt(0)
            & rows.open.gt(0)
            & rows.low.gt(0)
            & rows.high.ge(rows.low)
            & ~(flat & locked)
        )
        eligible[i, j] = (
            valid.to_numpy()
            & ~paused[i, j]
            & ~flagged[i, j]
            & (dates.values[i] >= anniversary[j])
            & (i < delisted[j])
        )
    return Market(
        dates, symbols, opening, closing, adj, upper, lower, paused, eligible, delisted
    )


@dataclass(frozen=True)
class Ranking:
    top: tuple[int, ...]
    ordinal: np.ndarray


def rank_day(values, ids, symbols):
    """Rank all complete names once. Zero indicates an ineligible position."""
    valid = np.isfinite(values).all(axis=1)
    keys = ids[valid]
    ordinal = np.zeros(len(symbols), dtype=np.int32)
    if len(keys):
        ranks = pd.DataFrame(values[valid]).rank(method="average", pct=True)
        score = ranks.mean(axis=1).to_numpy()
        keys = keys[np.lexsort((np.asarray(symbols)[keys], -score))]
        ordinal[keys] = np.arange(1, len(keys) + 1)
    return Ranking(tuple(int(j) for j in keys[:SIZE]), ordinal)


def control_input(factors, mode, cut):
    """Apply the perturbation at the input boundary, before ranking or date selection."""
    if mode == "FUTURE":
        first = factors.index.get_level_values(0).searchsorted(cut, side="right")
        check(0 < first < len(factors), "Invalid perturbation window")
        values = factors.to_numpy(copy=True, dtype=float)
        values[first:] *= -1.0
    elif mode == "ALLNAN":
        values = np.broadcast_to(np.nan, factors.shape)
    else:
        return factors
    return pd.DataFrame(values, index=factors.index, columns=factors.columns, copy=False)


def rankings(market, factors, mode, cut):
    check(mode in ("S0", *CONTROLS), "Unknown signal control")
    check(
        isinstance(factors.index, pd.MultiIndex) and factors.index.names == ["signal_date", ID],
        "Unexpected key schema",
    )
    check(
        factors.columns.is_unique and len(factors.columns) == COUNT, "Incomplete frozen columns"
    )
    days = factors.index.get_level_values(0)
    check(
        isinstance(days, pd.DatetimeIndex)
        and days.tz is None
        and days.is_monotonic_increasing
        and days.unique().as_unit("ns").equals(market.dates.as_unit("ns")),
        "Factor calendar must exactly match released dates",
    )
    panel = control_input(factors, mode, cut)
    rng = np.random.default_rng(SEED)
    slots = {}
    audit = Counter()
    for t in range(0, len(market.dates) - 1, INTERVAL):
        date = market.dates[t]
        ids = np.flatnonzero(market.eligible[t])
        a, b = days.searchsorted(date, "left"), days.searchsorted(date, "right")
        day = panel.iloc[a:b]
        labels = day.index.get_level_values(1)
        check(labels.is_unique, "Repeated symbol in decision universe")
        take = labels.get_indexer(market.symbols[ids])
        found = take >= 0
        values = np.full((len(ids), COUNT), np.nan)
        values[found] = day.to_numpy(dtype=float, copy=False)[take[found]]
        if mode == "SHUFFLE":
            values = values[rng.permutation(len(values))]
        rank = rank_day(values, ids, market.symbols)
        slots[t + 1] = rank
        audit["signals"] += 1
        audit["eligible"] += len(ids)
        audit["missing_rows"] += int((~found).sum())
        audit["complete"] += int(np.count_nonzero(rank.ordinal))
        audit["no_complete_names"] += int(not rank.top)
    return slots, dict(audit)


def rebalance(rank, positions):
    """Pre-commit orders from close holdings, including prior unfilled exits."""
    outstanding = sorted(j for j, p in positions.items() if p.pending > 0)
    check(len(outstanding) <= DROP and len(positions) <= SIZE, "Invalid carry")
    candidates = [
        j
        for j, p in positions.items()
        if p.pending <= 0 and (rank.ordinal[j] == 0 or rank.ordinal[j] > BUFFER)
    ]
    # The market symbol table is sorted ascending, including tie breaks among disqualified names.
    candidates.sort(key=lambda j: (rank.ordinal[j] != 0, -int(rank.ordinal[j]), j))
    exits = tuple(outstanding + candidates[: DROP - len(outstanding)])
    capacity = SIZE - len(positions) + len(exits)
    entries = tuple(j for j in rank.top if j not in positions)[:capacity]
    return exits, entries


def simulate(market, signals, scenario):
    check(scenario in SCENARIOS, "Unknown execution scenario")
    buy_rate = FEE + {"S1": 0.001, "S2": 0.002}.get(scenario, 0.0)
    cash = previous = CAPITAL
    bought = sold = realized = fees_paid = writeoff = 0.0
    positions = {}
    events = Counter()
    fills = []
    levels = []
    trace = {}
    minimum_cash = CAPITAL
    error_max = 0.0
    max_slots = max_exit_count = 0
    for t, date in enumerate(market.dates):
        # Decisions use only T's ordered list and positions carried from T's close.
        fresh = ()
        if t in signals:
            check(t > 0, "Missing prior decision close")
            exits, fresh = rebalance(signals[t], positions)
            check(len(exits) <= DROP and len(set(fresh)) == len(fresh), "Invalid rotation")
            trace[t] = (exits, fresh)
            max_exit_count = max(max_exit_count, len(exits))
            for j in exits:
                positions[j].pending = positions[j].units
            events["planned_additions"] += len(fresh)
        today_buy = today_sell = 0.0
        for j in list(positions):
            if t >= market.delisted[j] and not _positive(price(market, t, j)):
                p = positions.pop(j)
                writeoff += p.units * p.mark
                realized -= p.paid
                fills.append((date, -1.0))
                events["delisting_writeoffs"] += 1

        pretrade = cash
        for j, p in positions.items():
            quote = price(market, t, j)
            pretrade += p.units * (quote if _positive(quote) else p.mark)
        for j in list(positions):
            p = positions[j]
            if p.pending <= 0:
                continue
            quote = price(market, t, j)
            if not _positive(quote):
                events["deferred_unavailable_sells"] += 1
                continue
            floor = market.lower[t, j]
            if _positive(floor) and market.opening[t, j] <= floor + HALF_TICK + 1e-6:
                events["deferred_limit_down_sells"] += 1
                continue
            if not _positive(floor) or floor >= 99999:
                events["sold_missing_or_exempt_floor"] += 1
            gross = p.units * quote
            net = gross * (1 - FEE)
            today_sell += gross
            cash += net
            realized += net - p.paid
            fills.append((date, net / p.paid - 1.0))
            del positions[j]
            events["sales"] += 1

        # Pending reductions still occupy a slot. No next-best name replaces a refusal.
        capacity = SIZE - len(positions)
        events["unfilled_due_to_locked_slots"] += max(0, len(fresh) - capacity)
        orders = []
        for j in fresh[:capacity]:
            check(j not in positions and market.eligible[t - 1, j], "Unexpected opening order")
            quote = price(market, t, j)
            if not _positive(quote) or t >= market.delisted[j]:
                events["unavailable_buys"] += 1
                continue
            ratio, reason = _buy_ratio(market, t, j, scenario)
            if reason:
                events[reason] += 1
            if ratio > 0:
                orders.append((j, quote, ratio * pretrade / SIZE))
        need = math.fsum(row[2] for row in orders) * (1 + buy_rate)
        scale = min(1.0, cash / need) if need > 0 else 0.0
        if need > cash + 1e-8:
            events["cash_scaled_rebalances"] += 1
        for j, quote, desired in orders:
            gross = desired * scale
            if gross <= 1e-8:
                events["cash_blocked_buys"] += 1
                continue
            if not _positive(market.upper[t, j]) or market.upper[t, j] >= 99999:
                events["bought_missing_or_exempt_cap"] += 1
            paid = gross * (1 + buy_rate)
            cash -= paid
            today_buy += gross
            positions[j] = Position(gross / quote, paid, quote)
            events["buys"] += 1
        check(cash >= -1e-6 and len(positions) <= SIZE, "Borrowing or excess exposure")
        cash = max(cash, 0.0)
        fees = today_buy * buy_rate + today_sell * FEE
        fees_paid += fees
        bought += today_buy
        sold += today_sell
        marked = unrealized = 0.0
        for j, p in positions.items():
            close = market.closing[t, j]
            adjustment = market.adj[t, j]
            if not market.paused[t, j] and _positive(close) and _positive(adjustment):
                p.mark = close * adjustment
            else:
                events["stale_position_days"] += 1
            value = p.units * p.mark
            marked += value
            unrealized += value - p.paid
        total = cash + marked
        error = max(
            abs(total - CAPITAL - realized - unrealized),
            abs(cash - CAPITAL - sold + bought + fees_paid),
        )
        error_max = max(error_max, error)
        check(_positive(total) and error <= max(1e-5, total * 1e-10), "Ledger mismatch")
        max_slots = max(max_slots, len(positions))
        minimum_cash = min(minimum_cash, cash)
        levels.append(
            (date, total, marked, today_buy, today_sell, fees, total - previous + fees)
        )
        previous = total
    nav = pd.DataFrame(
        levels,
        columns=[
            "trade_date",
            "total_asset",
            "market_value",
            "buy_notional",
            "sell_notional",
            "fees",
            "gross_pnl",
        ],
    )
    trades = pd.DataFrame(fills, columns=["actual_exit_date", "ret"]).astype(
        {"actual_exit_date": "datetime64[ns]", "ret": "float64"}
    )
    turnover = (nav.buy_notional + nav.sell_notional) / (2 * nav.total_asset.shift(1))
    last = len(market.dates) - 1
    delayed = [j for j, p in positions.items() if p.pending > 0]
    stale = [
        j
        for j in positions
        if market.paused[last, j]
        or not _positive(market.closing[last, j])
        or not _positive(market.adj[last, j])
    ]
    info = {
        "completed_trades": len(trades),
        "terminal_positions": len(positions),
        "terminal_market_value": float(marked),
        "terminal_cash": float(cash),
        "terminal_unrealized_pnl": float(unrealized),
        "terminal_deferred_sells": len(delayed),
        "terminal_deferred_market_value": float(
            sum(positions[j].units * positions[j].mark for j in delayed)
        ),
        "terminal_stale_names": len(stale),
        "terminal_stale_market_value": float(
            sum(positions[j].units * positions[j].mark for j in stale)
        ),
        "delisting_writeoffs": int(events["delisting_writeoffs"]),
        "delisting_mark_lost": float(writeoff),
        "stale_position_days": int(events["stale_position_days"]),
        "max_names": max_slots,
        "max_exit_intents": max_exit_count,
        "fees": float(fees_paid),
        "gross_pnl": float(nav.gross_pnl.sum()),
        "net_pnl": float(total - CAPITAL),
        "buy_notional": float(bought),
        "sell_notional": float(sold),
        "annualized_turnover": float(turnover.iloc[1:].mean() * 252),
        "buy_bps": round(buy_rate * 10000),
        "sell_bps": 10,
        "final_asset": float(total),
        "minimum_cash": float(minimum_cash),
        "accounting_max_abs_error": float(error_max),
        "events": dict(events),
    }
    return nav, trades, info, trace


def check_perturbation(market, cut, base, base_trace, actual, trace):
    prefix = [t for t in base_trace if market.dates[t - 1] <= cut]
    suffix = [t for t in base_trace if market.dates[t - 1] > cut]
    check(set(trace) == set(base_trace) and prefix and suffix, "Incomplete perturbation window")
    check(all(trace[t] == base_trace[t] for t in prefix), "Earlier selections changed")
    changed = sum(trace[t] != base_trace[t] for t in suffix)
    mask = base.trade_date.le(cut)
    pd.testing.assert_frame_equal(base.loc[mask], actual.loc[mask], check_exact=True)
    return {
        # No later orders can change when every signal is missing. In that
        # case preserve the cash ledger and do not claim a successful control.
        "passed": bool(changed),
        "status": "PASS" if changed else "INCONCLUSIVE_NO_CHANGED_ORDERS",
        "cut": str(cut.date()),
        "prior_orders_checked": len(prefix),
        "later_order_dates_changed": int(changed),
        "identical_nav_days": int(mask.sum()),
    }


def run(factors, out: Path, end: pd.Timestamp, scenarios: tuple):
    end = pd.Timestamp(end)
    check(end in (DEV_END, LAST), "Invalid evaluation boundary")
    check(
        scenarios
        and set(scenarios) <= set(SCENARIOS + CONTROLS)
        and len(set(scenarios)) == len(scenarios),
        "Unknown or repeated scenario",
    )
    dates = factors.index.get_level_values(0)
    check(dates.min() == FIRST and dates.max() == end, "Release and signal dates differ")
    market = load_market(end)
    cut = DEV_CUT if end == DEV_END else FULL_CUT
    folder = Path(out) / "private" / "accounts" / CODE
    ordinary, coverage = rankings(market, factors, "S0", cut)
    report = {
        "code": CODE,
        "first_date": str(FIRST.date()),
        "last_date": str(end.date()),
        "initial_capital": CAPITAL,
        "calendar_days": len(market.dates),
        "factor_count": COUNT,
        "selection": coverage,
        "shuffle_seed": SEED,
        "scenarios": {},
        "trade_policy": "Ten-session decisions with 50 seats. Only missing or below-rank-80 positions can exit. Five exit intents maximum, including pending orders. Next open only for new names. No retained position is resized.",
        "turnover": "Annualized daily mean of half the sum of actual purchases and sales divided by prior closing equity. Includes deployment.",
        "costs": "Ten basis points per side plus the buy stress when applicable. Gross P&L adds back actual fees on the same fills.",
        "marks": "Continuous adjusted units. A missing or suspended mark carries the prior price. Non-trading delistings are written off at zero recovery. Terminal exposure remains marked.",
        "limitations": "No indivisible lots, minimum commissions, capacity, queue position or exact corporate-action settlement. Gap stress and opening fills use the same opening print. S3 duplicates the standing upper-limit buy block.",
    }
    baseline = None
    if set(scenarios) & {"S0", "FUTURE", "S3"}:
        baseline = simulate(market, ordinary, "S0")
    for scenario in scenarios:
        if scenario in CONTROLS:
            inputs, summary = rankings(market, factors, scenario, cut)
            report[scenario.lower() + "_selection"] = summary
        else:
            inputs = ordinary
        if scenario == "S0":
            nav, trades, detail, trace = baseline
        else:
            nav, trades, detail, trace = simulate(
                market, inputs, scenario if scenario in SCENARIOS else "S0"
            )
        if scenario == "ALLNAN":
            check(
                nav.total_asset.eq(CAPITAL).all()
                and nav.market_value.eq(0).all()
                and trades.empty
                and detail["fees"] == 0,
                "Missing-input control held risk",
            )
        if scenario == "FUTURE":
            report["future"] = check_perturbation(
                market, cut, baseline[0], baseline[3], nav, trace
            )
        if scenario == "S3":
            pd.testing.assert_frame_equal(nav, baseline[0], check_exact=True)
            pd.testing.assert_frame_equal(trades, baseline[1], check_exact=True)
        dest = folder / scenario
        dest.mkdir(parents=True, exist_ok=True)
        for name, frame in [("nav", nav), ("trades", trades)]:
            path = dest / f"{name}.parquet"
            frame.to_parquet(path, index=False)
            detail[name + "_sha256"] = sha256(path.read_bytes()).hexdigest()
        report["scenarios"][scenario] = detail
    return report
