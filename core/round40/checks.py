"""Ledger controls, slot-level effects and audit of actual sizing after compounding."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .contract import (
    CODES,
    KEY,
    OUT,
    PERIODS,
    PRIVATE,
    SCENARIOS,
    digest,
    read,
    require,
    save,
    verify,
)
from .stats import capital_mix


def nav(group, code):
    p = PRIVATE / group / code / "S0"
    receipt = read(p / "receipt.json")
    require(
        all(
            digest(p / f"{name}.parquet") == receipt[name + "_sha256"]
            for name in ["nav", "trades", "orders"]
        ),
        "Control digest",
    )
    return (
        pd.read_parquet(p / "nav.parquet")
        .set_index("trade_date", verify_integrity=True)
        .total_asset
    )


def books(group):
    frames = {c: nav(group, c) for c in CODES[:6]}
    for w, c in zip((0.80, 0.70), CODES[6:], strict=True):
        frames[c] = capital_mix(frames["R7_REF"], frames["SLEEVE_B_ONLY"], w)[0]
    return frames


def summary():
    original = books("accounts")
    zero = books("ALLNAN")
    random = books("SHUFFLE")
    df = []
    for code in CODES:
        base = original["R7_REF"]
        pd.testing.assert_series_equal(zero[code], base, check_names=False, check_exact=True)
        a, b = original[code], random[code]
        require(
            a.index.equals(b.index) and (a.equals(b) == (code == "R7_REF")),
            "Unexpected shuffle effect",
        )
        for period, (start, end) in PERIODS.items():
            one = {
                "code": code,
                "period": period,
                "allnan_exact": True,
                "allnan_max_nav_error": float((zero[code] - base).abs().max()),
            }
            for name, v in [("base", base), ("actual", a), ("shuffle", b)]:
                d = v.pct_change(fill_method=None).dropna().loc[start:end]
                one[name + "_sharpe"] = float(d.mean() / d.std(ddof=1) * np.sqrt(252))
            one["actual_minus_shuffle"] = one["actual_sharpe"] - one["shuffle_sharpe"]
            df.append(one)
    return pd.DataFrame(df)


def load(c, file, s="S0"):
    return pd.read_parquet(PRIVATE / "accounts" / c / s / (file + ".parquet"))


def slot_audit():
    rows = []
    for s in SCENARIOS:
        ref = load("R7_REF", "orders", s)
        first = load("R7_REF", "orders").groupby("signal_date").head(1)
        first_index = pd.MultiIndex.from_frame(first[KEY])
        one = ref.set_index(KEY)
        one = one.loc[one.index.isin(first_index)]
        rt = load("R7_REF", "trades", s).set_index(KEY, verify_integrity=True)
        rt = rt.loc[rt.index.isin(first_index)]
        for code in ["P2_HALF", "P2_SKIP"]:
            picks = load(code, "orders", s).set_index(KEY, verify_integrity=True)
            require(picks.index.isin(ref.set_index(KEY).index).all(), "Unexpected promotion")
            pd.testing.assert_frame_equal(
                one, picks.loc[picks.index.isin(first_index)], check_exact=True
            )
            t = load(code, "trades", s).set_index(KEY, verify_integrity=True)
            t = t.loc[t.index.isin(first_index)]
            matched = t.index.intersection(rt.index)
            active = t.loc[matched]
            desired = active.target_name_budget / active.entry_portfolio_nav
            expected = rt.loc[matched].target_name_budget / rt.loc[matched].entry_portfolio_nav
            np.testing.assert_allclose(desired, expected, atol=1e-12, rtol=0)
            if s == "S0":
                require(len(t) == len(rt) == len(matched), "First slot fills changed")
                pd.testing.assert_frame_equal(
                    active[["entry_date", "actual_exit_date", "entry_price", "exit_price"]],
                    rt.loc[
                        matched, ["entry_date", "actual_exit_date", "entry_price", "exit_price"]
                    ],
                    check_exact=True,
                )
            rows.append(
                {
                    "code": code,
                    "scenario": s,
                    "same_first_orders": len(one),
                    "first_signal_and_target_exact": True,
                    "reference_first_fills": len(rt),
                    "actual_first_fills": len(t),
                    "matched_first_fills": len(matched),
                    "max_target_fraction_error": float((desired - expected).abs().max()),
                    "different_lots_on_matched": int(
                        (active.initial_quantity != rt.loc[matched].initial_quantity).sum()
                    ),
                }
            )
    return pd.DataFrame(rows)


def slot_effects():
    base = load("R7_REF", "orders")
    base_set = base.groupby("signal_date").instrument_id.agg(tuple)
    out = []
    for c in CODES[:6]:
        orders = load(c, "orders")
        picked = orders.groupby("signal_date").instrument_id.agg(tuple)
        common = base_set.index.intersection(picked.index)
        pairs = list(zip(base_set.loc[common], picked.loc[common], strict=True))
        row = {
            "code": c,
            "shared_days": len(common),
            "added_days": len(picked) - len(common),
            "lost_days": len(base_set) - len(common),
            "different_first": sum(a[0] != b[0] for a, b in pairs),
            "different_top2": sum(a != b for a, b in pairs),
            "different_set": sum(set(a) != set(b) for a, b in pairs),
        }
        if c in ("P2_HALF", "P2_SKIP"):
            triggers = pd.read_parquet(PRIVATE / "target.parquet")
            triggers = triggers.loc[
                triggers["trigger_half" if c == "P2_HALF" else "trigger_skip"]
            ].set_index(KEY)
            orig = load("R7_REF", "trades").set_index(KEY)
            obs = load(c, "trades").set_index(KEY)
            for label, start, end in [
                ("full", "2018", "2026-07-24"),
                ("dev", "2018", "2023-12-29"),
                ("holdout", "2024", "2026-07-24"),
            ]:
                target = triggers.loc[
                    triggers.index.get_level_values(0)
                    .to_series(index=triggers.index)
                    .between(start, end)
                ]
                matched = orig.index.intersection(target.index)
                actual = obs.index.intersection(target.index)
                row[label + "_triggers"] = len(target)
                row[label + "_old_fills"] = len(matched)
                row[label + "_new_fills"] = len(actual)
                row[label + "_old_mean_ret"] = float(orig.loc[matched].ret.mean())
                row[label + "_new_mean_ret"] = (
                    float(obs.loc[actual].ret.mean()) if len(actual) else None
                )
                row[label + "_old_missed"] = len(matched.difference(actual))
                row[label + "_reduced_quantity"] = int(
                    (
                        obs.initial_quantity.reindex(matched).fillna(0)
                        < orig.initial_quantity.loc[matched]
                    ).sum()
                )
                if c == "P2_SKIP":
                    require(not len(actual), "Blocked slot traded")
        out.append(row)
    return pd.DataFrame(out)


def main():
    verify()
    controls = summary()
    slots = slot_audit()
    effects = slot_effects()
    expected = read(OUT / "native_receipts.json")
    require(
        all(
            v["label_check"]["status"] == "exact"
            for v in expected
            if v["validation_hooks"] is None
        ),
        "S0 or non-slippage stress outcome mismatch",
    )
    controls.to_csv(OUT / "controls.csv", index=False)
    slots.to_csv(OUT / "first_slot.csv", index=False)
    effects.to_csv(OUT / "order_effects.csv", index=False)
    audited = [v for v in expected if v["validation_hooks"] is None]
    save(
        OUT / "checks.json",
        {
            "allnan_nav_exact": True,
            "allnan_designs": 8,
            "within_day_shuffle_responded": 7,
            "native_outcome_checks": len(audited),
            "native_trades_checked": sum(v["completed_trades"] for v in audited),
            "rank1_target_verified": True,
            "rank1_fills_s0_verified": True,
            "interpretation": "ALLNAN verifies failover. One shuffle detects wiring issues only. Future perturbation tests order timing, not upstream factor provenance.",
        },
    )


if __name__ == "__main__":
    main()
