"""Descriptive matched fills after the acceptance decision. No new strategy or thresholds."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.round40.contract import KEY, digest, read, require, save

from .development import DAY, END, OUT, PRIVATE


def load(code, name):
    return pd.read_parquet(PRIVATE / "acceptance" / code / "S0" / f"{name}.parquet")


def main():
    gate = read(OUT / "acceptance_gates.json")
    require(
        gate["integrity_pass"]
        and all(digest(OUT / f) == h for f, h in gate["tables_sha256"].items()),
        "Acceptance evidence",
    )
    evidence = read(OUT / "acceptance_receipts.json")
    require(
        {row["code"] for row in evidence} == {"R7_REF", "P2_SMOOTH"} and len(evidence) == 12,
        "Scope",
    )
    for r in evidence:
        p = PRIVATE / "acceptance" / r["code"] / r["scenario"]
        require(
            all(
                digest(p / (k + ".parquet")) == r[k + "_sha256"]
                for k in ["nav", "trades", "orders"]
            ),
            "Ledger changed",
        )
    orders = load("R7_REF", "orders")
    changes = load("P2_SMOOTH", "orders")
    pd.testing.assert_frame_equal(
        orders[KEY + ["score"]], changes[KEY + ["score"]], check_exact=True
    )
    leaders = orders.groupby(DAY).cumcount().eq(0)
    pd.testing.assert_frame_equal(orders.loc[leaders], changes.loc[leaders], check_exact=True)
    b = load("R7_REF", "trades").set_index(KEY, verify_integrity=True)
    c = load("P2_SMOOTH", "trades").set_index(KEY, verify_integrity=True)
    require(
        b.index.difference(c.index).empty and c.index.difference(b.index).empty,
        "Different fills",
    )
    c = c.reindex(b.index)
    pd.testing.assert_frame_equal(
        b[["entry_date", "entry_price", "actual_exit_date", "exit_price"]],
        c[["entry_date", "entry_price", "actual_exit_date", "exit_price"]],
        check_exact=True,
    )
    hit = changes.allocation_multiplier.lt(orders.allocation_multiplier)
    tags = orders[KEY].copy()
    tags["group"] = np.select(
        [leaders, hit], ["first", "second_reduced"], default="second_other"
    )
    tags["cut"] = 1 - changes.allocation_multiplier / orders.allocation_multiplier
    audit = tags.set_index(KEY).join(
        b[["ret", "buy_cost", "initial_quantity", "actual_exit_date"]]
    )
    audit["actual_lots"] = c.initial_quantity

    def pnl(t):
        return t.sell_proceeds + t.cash_dividend - t.buy_cost

    audit["pnl_delta"] = pnl(c) - pnl(b)
    both = tags.set_index(KEY).reindex(b.index)
    require(
        np.allclose(
            c.target_name_budget / c.entry_portfolio_nav,
            (b.target_name_budget / b.entry_portfolio_nav) * (1 - both.cut),
            atol=1e-12,
            rtol=0,
        ),
        "Wrong target percentage",
    )
    rows = []
    for name, x in [
        ("full", audit),
        ("dev", audit.loc[audit.index.get_level_values(0) < END]),
        ("holdout", audit.loc[audit.index.get_level_values(0) >= END]),
    ]:
        for slot, y in x.groupby("group"):
            z = y.dropna(subset=["ret"])
            cut = z.cut
            rows.append(
                {
                    "period_by_order": name,
                    "slot": slot,
                    "orders": len(y),
                    "fills": len(z),
                    "smaller_lots": int(z.actual_lots.lt(z.initial_quantity).sum()),
                    "same_lots": int(z.actual_lots.eq(z.initial_quantity).sum()),
                    "higher_lots": int(z.actual_lots.gt(z.initial_quantity).sum()),
                    "avg_original_ret": z.ret.mean(),
                    "median_original_ret": z.ret.median(),
                    "mean_cut": cut.mean(),
                    "weighted_by_cut": np.average(z.ret, weights=cut)
                    if cut.sum() > 0
                    else None,
                    "weighted_by_initial_notional_cut": np.average(
                        z.ret, weights=cut * z.buy_cost
                    )
                    if cut.sum() > 0
                    else None,
                    "net_pnl_difference": z.pnl_delta.sum(),
                }
            )
    a = pd.DataFrame(rows)
    gain = (
        load("P2_SMOOTH", "nav").total_asset.iloc[-1]
        - load("R7_REF", "nav").total_asset.iloc[-1]
    )
    require(
        abs(a.loc[a.period_by_order.eq("full"), "net_pnl_difference"].sum() - gain) < 1e-5,
        "PnL reconciliation",
    )
    a.to_csv(OUT / "matched_fills.csv", index=False)
    decision = {
        "decision": gate["decision"],
        "baseline": "R7_FS01122_DUAL90_10_CLEAN",
        "development_eligible": ["P2_SMOOTH"],
        "historical_acceptance": gate["status"],
        "failed": gate["failed"],
        "failed_economic": gate["failed_economic"],
        "failed_stress": gate["failed_stress"],
        "holdout_data_used_for_tuning": False,
        "fresh_validation": False,
        "PRODUCTION_CONFIG_CHANGED": False,
        "AUTO_PROMOTE": False,
        "rank1_order_count": int(leaders.sum()),
        "unchanged_rank1_targets": True,
        "same_filled_names_dates_prices": True,
        "terminal_nav_gain": float(gain),
        "scope": "Development diagnostics and one frozen historical evaluation. No live orders or new data.",
        "evidence_sha256": {
            p.name: digest(p)
            for p in sorted(OUT.iterdir())
            if p.suffix in [".json", ".csv"] and p.name != "decision.json"
        },
    }
    save(OUT / "decision.json", decision)
    print(a.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
