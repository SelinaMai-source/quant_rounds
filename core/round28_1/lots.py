"""Exact lot attribution and original sizing-path reconciliation."""

import numpy as np
import pandas as pd

LOT = ["entry_date", "sleeve_id", "cohort_id", "instrument_id"]


def book(folder, name):
    return pd.read_parquet(folder / f"{name}.parquet")


def fills(folder):
    costs = book(folder, "costs")
    buys = costs.loc[costs["side"].eq("buy")].rename(columns={"trade_date": "entry_date"})
    if buys.duplicated(LOT).any():
        raise AssertionError("native Round28 has repeated buy fills in one lot key")
    buys = buys.assign(entry_reference=buys["price"] - buys["slippage_cost"] / buys["quantity"])
    trades = book(folder, "trades")
    terminal = book(folder, "terminal")
    if not trades.empty and not trades["initial_quantity"].eq(trades["exit_quantity"]).all():
        raise ValueError("share-changing action requires exact corporate-action lot normalization")
    if not book(folder, "cashflows").empty:
        raise ValueError("non-empty native cash flows require explicit allocation before matching")
    realized = trades[LOT + ["exit_reference_price", "exit_quantity", "exit_price", "cash_dividend",
                             "sell_commission", "sell_transfer_fee", "stamp_tax", "net_pnl",
                             "entry_portfolio_nav", "actual_exit_date"]].copy()
    realized = realized.assign(state="CLOSED")
    if not terminal.empty:
        active = terminal[LOT + ["quantity", "last_close", "unrealized_pnl"]].rename(columns={
            "last_close": "exit_reference_price", "quantity": "exit_quantity", "unrealized_pnl": "net_pnl"})
        active = active.assign(state="TERMINAL", exit_price=active["exit_reference_price"], cash_dividend=0.0,
                               sell_commission=0.0, sell_transfer_fee=0.0, stamp_tax=0.0)
        realized = pd.concat([realized, active], ignore_index=True)
    row = buys.merge(realized, on=LOT, validate="one_to_one")
    if len(row) != len(buys) or not row["quantity"].eq(row["exit_quantity"]).all():
        raise AssertionError("one native buy must be fully closed or terminal-marked")
    commission = row["commission"] + row["sell_commission"]
    transfer = row["transfer_fee"] + row["sell_transfer_fee"]
    sell_slippage = row["exit_quantity"] * (row["exit_reference_price"] - row["exit_price"])
    row["slippage_cny"] = row["slippage_cost"] + sell_slippage
    row["explicit_fees"] = commission + transfer + row["stamp_tax_y"]
    row["effective_fees"] = row["explicit_fees"] + row["slippage_cny"]
    row["raw_profit_per_share"] = row["exit_reference_price"] - row["entry_reference"] + row["cash_dividend"] / row["quantity"]
    if not np.allclose(row["raw_profit_per_share"] * row["quantity"] - row["effective_fees"],
                       row["net_pnl"], atol=1e-6, rtol=1e-13):
        raise AssertionError("lot gross, slippage, explicit fees and net do not reconcile")
    row["fraction"] = row["allocation_multiplier"] * row["selection_rank"].map({1: .30, 2: .10})
    row["nav_before_buy"] = row["target_name_budget"] / row["fraction"]
    if not np.allclose(row.loc[row["state"].eq("CLOSED"), "nav_before_buy"],
                       row.loc[row["state"].eq("CLOSED"), "entry_portfolio_nav"], rtol=1e-14):
        raise AssertionError("archived account sizing basis identity failed")
    planned = book(folder, "orders")
    plans = planned.loc[planned["side"].eq("buy") & planned["scheduled_date"].notna()].copy()
    plans["planned_fraction"] = plans["allocation_multiplier"] * plans["selection_rank"].map({1: .30, 2: .10})
    total = plans.groupby("scheduled_date")["planned_fraction"].sum()
    sleeve = book(folder, "sleeve_states").sort_values(["sleeve_id", "trade_date"])
    sleeve["before_cash"] = sleeve.groupby("sleeve_id")["cash"].shift().fillna(150_000)
    row = row.merge(sleeve[["trade_date", "sleeve_id", "before_cash"]].rename(columns={"trade_date": "entry_date"}),
                    on=["entry_date", "sleeve_id"], validate="many_to_one")
    row["cash_cap"] = row["target_name_budget"] * np.minimum(
        1., row["before_cash"] / (row["nav_before_buy"] * row["entry_date"].map(total)))
    buy_rate = (row["commission"] + row["transfer_fee"]) / row["notional"]
    unit_cost = row["price"] * (1 + buy_rate)
    calculated = np.floor((row["cash_cap"] + 1e-8) / (100 * unit_cost)).astype(int) * 100
    if not row["quantity"].eq(calculated).all():
        raise AssertionError("cash caps do not produce the native lot sizes")
    row["lot_rounding_shares"] = row["quantity"] - row["cash_cap"] / unit_cost
    return row.set_index(LOT).sort_index()


def decompose(base, other):
    a, b = fills(base), fills(other)
    common = a.index.intersection(b.index)
    dropped = a.loc[a.index.difference(b.index)]
    added = b.loc[b.index.difference(a.index)]
    p, q = a.loc[common], b.loc[common]
    symmetric = pd.DataFrame(index=common)
    symmetric["q_change_cny"] = (q["quantity"] - p["quantity"]) * (q["raw_profit_per_share"] + p["raw_profit_per_share"]) / 2
    symmetric["pi_change_cny"] = (q["raw_profit_per_share"] - p["raw_profit_per_share"]) * (q["quantity"] + p["quantity"]) / 2
    symmetric["explicit_fee_effect_cny"] = -(q["explicit_fees"] - p["explicit_fees"])
    symmetric["slippage_effect_cny"] = -(q["slippage_cny"] - p["slippage_cny"])
    symmetric["net_change_cny"] = q["net_pnl"] - p["net_pnl"]
    symmetric["budget_fraction_target_cny"] = (q["fraction"] - p["fraction"]) * (q["nav_before_buy"] + p["nav_before_buy"]) / 2
    symmetric["nav_path_target_cny"] = (q["nav_before_buy"] - p["nav_before_buy"]) * (q["fraction"] + p["fraction"]) / 2
    symmetric["cash_constraint_change_cny"] = (q["cash_cap"] - q["target_name_budget"]) - (p["cash_cap"] - p["target_name_budget"])
    symmetric["lot_rounding_delta_shares"] = q["lot_rounding_shares"] - p["lot_rounding_shares"]
    symmetric["qty_changed"] = q["quantity"].ne(p["quantity"])
    symmetric["rank_changed"] = q["selection_rank"].ne(p["selection_rank"])
    symmetric["exit_date_changed"] = q["actual_exit_date"].fillna(pd.Timestamp.max).ne(p["actual_exit_date"].fillna(pd.Timestamp.max))
    cash = [book(path, "nav")["total_asset"].iloc[-1] for path in (base, other)]
    native = cash[1] - cash[0]
    implied = float(added["net_pnl"].sum() - dropped["net_pnl"].sum() + symmetric["net_change_cny"].sum())
    formula = symmetric[["q_change_cny", "pi_change_cny", "explicit_fee_effect_cny", "slippage_effect_cny"]].sum(axis=1)
    if not np.allclose(formula, symmetric["net_change_cny"], atol=1e-6) or abs(native - implied) > 1e-5:
        raise AssertionError("wealth reconciliation failed")
    closed_a, closed_b = [x.loc[x["state"].eq("CLOSED")] for x in (a, b)]
    old_common = closed_a.index.intersection(closed_b.index)
    old_added = closed_b.loc[closed_b.index.difference(closed_a.index)]
    old_dropped = closed_a.loc[closed_a.index.difference(closed_b.index)]
    switches = pd.concat([added["net_pnl"], -dropped["net_pnl"]])
    critical = switches.abs().nlargest(min(5, len(switches))).index
    return {
        "wealth_change_cny": native, "added_lots": len(added), "removed_lots": len(dropped), "common_lots": len(common),
        "added_pnl_cny": float(added["net_pnl"].sum()), "removed_pnl_cny": float(dropped["net_pnl"].sum()),
        "common_net_cny": float(symmetric["net_change_cny"].sum()),
        "common_quantity_cny": float(symmetric["q_change_cny"].sum()),
        "common_per_share_cny": float(symmetric["pi_change_cny"].sum()),
        "common_explicit_fee_cny": float(symmetric["explicit_fee_effect_cny"].sum()),
        "common_slippage_cny": float(symmetric["slippage_effect_cny"].sum()),
        "common_qty_changes": int(symmetric["qty_changed"].sum()), "common_rank_changes": int(symmetric["rank_changed"].sum()),
        "common_exit_changes": int(symmetric["exit_date_changed"].sum()),
        "common_target_budget_fraction_delta_cny": float(symmetric["budget_fraction_target_cny"].sum()),
        "common_target_nav_feedback_delta_cny": float(symmetric["nav_path_target_cny"].sum()),
        "common_cash_cap_path_delta_cny": float(symmetric["cash_constraint_change_cny"].sum()),
        "common_rounding_shares_delta": float(symmetric["lot_rounding_delta_shares"].sum()),
        "terminal_mark_pnl_delta_cny": float(b.loc[b["state"].eq("TERMINAL"), "net_pnl"].sum() - a.loc[a["state"].eq("TERMINAL"), "net_pnl"].sum()),
        "closed_pnl_delta_cny": float(closed_b["net_pnl"].sum() - closed_a["net_pnl"].sum()),
        "closed_added_less_removed_cny": float(old_added["net_pnl"].sum() - old_dropped["net_pnl"].sum()),
        "closed_common_pnl_delta_cny": float(closed_b.loc[old_common, "net_pnl"].sum() - closed_a.loc[old_common, "net_pnl"].sum()),
        "top5_absolute_changed_lots_signed_pnl_cny": float(switches.loc[critical].sum()),
        "other_real_cash_cny": 0.0, "reconciliation_error_cny": native - implied,
    }, symmetric
