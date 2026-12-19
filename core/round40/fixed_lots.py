"""Post-hoc check of locked share counts, independent of the native strategy runs.

Run from the worktree root with python -m core.round40.fixed_lots.
The original fill path and fees per share are held fixed. A sleeve running out
of opening cash invalidates that path. No substitutions or financing are allowed.
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

RESULT = Path(__file__).resolve().parents[2] / "result"
BASE = RESULT / "round7/R7_FS01122_DUAL90_10_CLEAN"
OUT = RESULT / "round40"
KEY = ["signal_date", "instrument_id"]
STATE = ["trade_date", "sleeve_id"]
INITIAL = 150_000.0
TOL = 1e-6
CODES = {"R7_REF": None, "P2_HALF": "trigger_half", "P2_SKIP": "trigger_skip"}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _max_error(calc, recorded, name):
    _require(calc.index.equals(recorded.index), f"Mismatched dates or keys for {name}")
    err = float(np.max(np.abs(calc.to_numpy(float) - recorded.to_numpy(float))))
    _require(err <= TOL, f"Unreconciled {name}, max error {err}")
    return err


def _bind(orders, target, trades):
    ordered = orders.sort_values(
        ["signal_date", "score", "instrument_id"], ascending=[True, False, True]
    ).copy()
    ordered["rank"] = ordered.groupby("signal_date").cumcount() + 1
    _require(ordered["rank"].max() <= 2, "Expected at most two reference orders")
    ranks = ordered.set_index(KEY, verify_integrity=True)["rank"]
    flags = target.set_index(KEY, verify_integrity=True)[["trigger_half", "trigger_skip"]]
    _require(
        flags.index.sort_values().equals(ranks.index[ranks.eq(2)].sort_values()),
        "Triggers must cover exactly the original second slots",
    )
    _require(
        not flags.isna().any().any()
        and all(pd.api.types.is_bool_dtype(t) for t in flags.dtypes),
        "Expected complete trigger flags",
    )
    bound = trades.set_index(KEY, verify_integrity=True).copy()
    _require(bound.index.isin(ranks.index).all(), "Unmatched baseline fill")
    bound["rank"] = ranks.reindex(bound.index)
    for flag in flags:
        bound[flag] = flags[flag].reindex(bound.index, fill_value=False)
    return bound.reset_index()


def _validate(trades, positions, days):
    t = trades
    _require(
        t.exit_phase.eq("close").all()
        and t.cash_dividend.eq(0).all()
        and t.exit_quantity.eq(t.initial_quantity).all(),
        "Unsupported cash events, non-close exit or quantity changes",
    )
    _require(
        t.initial_quantity.gt(0).all() and t.initial_quantity.mod(100).eq(0).all(),
        "Expected positive whole lots of 100",
    )
    _require(
        t.sleeve_id.isin([0, 1]).all()
        and t.entry_date.isin(days).all()
        and t.actual_exit_date.isin(days).all()
        and (t.signal_date < t.entry_date).all()
        and (t.entry_date < t.actual_exit_date).all(),
        "Unexpected sleeve, dates or trade order",
    )
    _max_error(
        t.initial_quantity * t.entry_price + t.buy_commission + t.buy_transfer_fee,
        t.buy_cost,
        "net purchases",
    )
    _max_error(
        t.exit_quantity * t.exit_price - t.sell_commission - t.sell_transfer_fee - t.stamp_tax,
        t.sell_proceeds,
        "net sales",
    )
    _max_error(t.sell_proceeds / t.buy_cost - 1, t.ret, "net returns")
    _max_error(positions.last_close * positions.quantity, positions.market_value, "marks")
    p = positions.merge(
        t[KEY + ["sleeve_id", "initial_quantity", "entry_date", "actual_exit_date"]],
        on=KEY + ["sleeve_id"],
        how="left",
        validate="many_to_one",
    )
    _require(
        p.quantity.eq(p.initial_quantity).all()
        and p.trade_date.isin(days).all()
        and p.trade_date.ge(p.entry_date).all()
        and p.trade_date.lt(p.actual_exit_date).all()
        and not p.duplicated(KEY + ["trade_date"]).any()
        and len(p)
        == int((days.get_indexer(t.actual_exit_date) - days.get_indexer(t.entry_date)).sum()),
        "Incomplete or mismatched position marks",
    )


def _scale(trades, code):
    qty = trades.initial_quantity.copy()
    flag = CODES[code]
    hit = trades[flag] if flag else pd.Series(False, index=trades.index)
    _require(trades.loc[hit, "rank"].eq(2).all(), "Unexpected first-place intervention")
    qty.loc[hit] = (qty.loc[hit] // 200) * 100 if code == "P2_HALF" else 0
    _require(
        qty.loc[~hit].equals(trades.loc[~hit, "initial_quantity"]),
        "Non-triggered quantity changed",
    )
    return qty


def _balances(trades, positions, qty, days):
    # Reconstruct each sleeve independently. A same-day exit is unavailable at the open.
    index = pd.MultiIndex.from_product([days, [0, 1]], names=STATE)
    ratio = qty / trades.initial_quantity
    scale = pd.Series(ratio.to_numpy(), index=pd.MultiIndex.from_frame(trades[KEY]))
    mark = scale.reindex(pd.MultiIndex.from_frame(positions[KEY])).to_numpy()
    book = pd.DataFrame(index=index)

    def aggregate(frame, col, values):
        return (
            values.groupby([frame[col], frame.sleeve_id]).sum().reindex(index, fill_value=0.0)
        )

    book["buys"] = aggregate(trades, "entry_date", trades.buy_cost * ratio)
    book["sells"] = aggregate(trades, "actual_exit_date", trades.sell_proceeds * ratio)
    book["market_value"] = aggregate(positions, "trade_date", positions.market_value * mark)
    book["cash"] = INITIAL + (book.sells - book.buys).groupby(level="sleeve_id").cumsum()
    book["opening_after_buys"] = (
        book.groupby(level="sleeve_id").cash.shift(fill_value=INITIAL) - book.buys
    )
    book["equity"] = book.cash + book.market_value
    _require(np.isfinite(book.to_numpy()).all(), "Missing or nonfinite balance")
    return book


def _funding(open_cash):
    deficits = -open_cash[open_cash.lt(-TOL)]
    return {
        "deficit_days": len(deficits),
        "first_deficit_date": str(deficits.index[0].date()) if len(deficits) else None,
        "max_deficit": float(deficits.max()) if len(deficits) else 0.0,
        "max_deficit_date": str(deficits.idxmax().date()) if len(deficits) else None,
        "min_cash_after_open_buys": float(open_cash.min()),
    }


def _diagnostics(book):
    by_sleeve = {str(i): _funding(book.opening_after_buys.xs(i, level=1)) for i in (0, 1)}
    opening = book.opening_after_buys.unstack()
    worst = _funding(opening.min(axis=1))
    out = {
        "self_financing": not worst["deficit_days"],
        "sleeves": by_sleeve,
        "worst_sleeve_by_day": worst,
        "max_combined_deficit_no_netting": float((-opening.clip(upper=0)).sum(axis=1).max()),
        "performance": None,
    }
    if out["self_financing"]:
        nav = book.equity.groupby(level=0).sum()
        _require(nav.gt(0).all() and nav.iloc[0] == 2 * INITIAL, "Invalid initial asset or NAV")
        dr = nav.pct_change(fill_method=None).dropna()
        out["performance"] = {
            "sharpe": float(dr.mean() / dr.std(ddof=1) * np.sqrt(252))
            if dr.std(ddof=1) > 0
            else None,
            "cagr": float(
                (nav.iloc[-1] / nav.iloc[0]) ** (365.25 / (nav.index[-1] - nav.index[0]).days)
                - 1
            ),
            "max_drawdown": float((nav / nav.cummax() - 1).min()),
            "terminal_asset": float(nav.iloc[-1]),
        }
    return out


def reconstruct(orders, target, trades, positions, nav, sleeve_states):
    reference = nav.set_index("trade_date", verify_integrity=True)
    days = reference.index
    _require(days.is_monotonic_increasing and len(days) > 1, "Unexpected calendar")
    states = sleeve_states.set_index(STATE, verify_integrity=True).sort_index()
    t = _bind(orders, target, trades)
    _validate(t, positions, days)
    reports = {}
    for code in CODES:
        qty = _scale(t, code)
        book = _balances(t, positions, qty, days)
        info = _diagnostics(book)
        changed = qty.ne(t.initial_quantity)
        info.update(
            {
                "unchanged_rank1_fills": int((~changed & t["rank"].eq(1)).sum()),
                "unchanged_rank2_fills": int((~changed & t["rank"].eq(2)).sum()),
                "changed_rank2_fills": int(changed.sum()),
                "dropped_rank2_fills": int(qty.eq(0).sum()),
            }
        )
        if code == "R7_REF":
            _require(info["self_financing"], "Reference failed opening cash check")
            daily = book.groupby(level=0).sum().rename(columns={"equity": "total_asset"})
            errors = {
                f"sleeve_{c}": _max_error(book[c], states[c], c)
                for c in ["cash", "market_value", "equity"]
            }
            errors.update(
                {
                    c: _max_error(daily[c], reference[c], c)
                    for c in ["cash", "market_value", "total_asset"]
                }
            )
            info["max_abs_daily_error"] = errors
            info["same_sleeve_open_buy_close_sell_days"] = int(
                (book.buys.gt(0) & book.sells.gt(0)).sum()
            )
        reports[code] = info
    return {
        "scope": "Post-hoc fixed-lot attribution only. Excluded from selection and promotion.",
        "method": "Original fills and exits. Same net cost, proceeds and close marks per share. Rank 1 and untriggered Rank 2 locked. Triggered Rank 2 half rounded down to 100 shares or omitted.",
        "funding": "Two independent sleeves with 150000 each. Debit all purchases at open before any close sales. Gaps measured on the unmodified prescribed path. No borrowing, transfers or resizing. Suppress performance if any sleeve has a deficit.",
        "tolerance": TOL,
        "days": len(days),
        "baseline_fills": len(t),
        "start": str(days[0].date()),
        "end": str(days[-1].date()),
        "cases": reports,
    }


def main():
    files = {k: BASE / f"{k}.parquet" for k in ["trades", "positions", "nav", "sleeve_states"]}
    files["orders"] = OUT / "private/accounts/R7_REF/S0/orders.parquet"
    files["target"] = OUT / "private/target.parquet"
    result = reconstruct(**{k: pd.read_parquet(f) for k, f in files.items()})
    result["sha256"] = {k: sha256(f.read_bytes()).hexdigest() for k, f in files.items()}
    (OUT / "fixed_lots.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(json.dumps(result["cases"], indent=2))


if __name__ == "__main__":
    main()
