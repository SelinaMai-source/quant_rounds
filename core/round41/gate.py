"""Seal development results before any later account can be opened."""

from __future__ import annotations

import csv
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from core.round40.contract import KEY, ROOT, digest, read, require, save

from .development import END, OUT, PRIVATE, baseline_trades
from .experiment import verify


def qualifies(wins, mean):
    return bool(wins >= 4 and np.isfinite(mean) and mean < 0)


def matched(actions, name):
    t = actions.loc[actions[name].lt(1) & actions.ret.notna()].copy()
    scaled = 1 - t[name]
    ledger = pd.read_parquet(PRIVATE / "accounts" / name / "S0/trades.parquet").set_index(
        KEY, verify_integrity=True
    )
    idx = pd.MultiIndex.from_frame(t[KEY])
    old = baseline_trades().set_index(KEY).loc[idx]
    np.testing.assert_array_equal(old.ret.to_numpy(), t.ret.to_numpy())
    q = ledger.initial_quantity.reindex(idx).fillna(0)
    before = old.initial_quantity
    return {
        "code": name,
        "triggered": int(actions[name].lt(1).sum()),
        "baseline_fills": len(t),
        "mean_ret": float(t.ret.mean()),
        "median_ret": float(t.ret.median()),
        "mean_reduction": float(scaled.mean()),
        "fraction_weighted_mean": float(np.average(t.ret, weights=scaled)),
        "notional_weighted_mean": float(np.average(t.ret, weights=scaled * t.buy_cost)),
        "above_20pct": int(t.ret.gt(0.20).sum()),
        "below_minus5pct": int(t.ret.lt(-0.05).sum()),
        "actual_lots_lower": int(q.lt(before).sum()),
        "actual_lots_unchanged": int(q.eq(before).sum()),
        "actual_lots_higher": int(q.gt(before).sum()),
        "no_longer_filled": int(q.eq(0).sum()),
        "net_removed_cost_at_original_size": float((scaled * t.buy_cost).sum()),
        "original_profit_scaled_by_reduction": float((scaled * t.ret * t.buy_cost).sum()),
    }


def decide():
    verify()
    require(read(OUT / "stats.json")["integrity_pass"], "Development integrity")
    daily = pd.read_parquet(PRIVATE / "actions.parquet")
    require(daily.signal_date.max() < END, "Clock cutoff")
    yearly = pd.read_csv(OUT / "yearly.csv")
    by_code = yearly.groupby("code").win.sum()
    require(yearly.year.max() == 2023 and by_code["P2_HALF"] == 2, "Frozen control")
    rows = [matched(daily, c) for c in ("P2_HALF", "P2_COND", "P2_SMOOTH")]
    eligible = []
    for row in rows:
        code = row["code"]
        row["winning_years"] = int(by_code[code])
        row["passes"] = code != "P2_HALF" and qualifies(row["winning_years"], row["mean_ret"])
        if row["passes"]:
            eligible.append(code)
    pd.DataFrame(rows).to_csv(OUT / "hits.csv", index=False)
    evidence = [
        OUT / n
        for n in [
            "frozen_manifest.json",
            "metrics.csv",
            "dsr.csv",
            "native_receipts.json",
            "yearly.csv",
            "paired.csv",
            "stats.json",
            "hits.csv",
            "ordering.csv",
            "margin_folds.json",
        ]
    ]
    evidence.extend(
        ROOT / "core/round41" / name
        for name in ["experiment.py", "native.py", "stats.py", "gate.py", "development.py"]
    )
    return {
        "as_of": "2023-12-29",
        "eligible": eligible,
        "policy_results": rows,
        "margin_eligible": False,
        "criteria": "At least four years above R7 AND strictly negative unweighted mean of affected original fills. Actual lots are an additional diagnostic.",
        "inputs": {str(p.relative_to(ROOT)): digest(p) for p in evidence},
    }


def seal():
    target = OUT / "development_gate.json"
    lock = OUT / "acceptance_lock.json"
    require(not lock.exists(), "Already sealed")
    results = decide()
    save(target, results)
    with (OUT / "dsr.csv").open() as f:
        dispersion = float(next(csv.DictReader(f))["cross_design_std"])
    save(
        lock,
        {
            "sealed_utc": datetime.now(UTC).isoformat(),
            "allowed": ["R7_REF", *results["eligible"]],
            "development_gate_sha256": digest(target),
            "development_daily_sr_std": dispersion,
            "full": ["2018-01-02", "2026-07-24"],
            "holdout": ["2024-01-01", "2026-07-24"],
            "last_signal": "2026-06-01",
            "rules": "One pass through full and holdout. Risk CDF stays at the last 252 mature development second slots. Only the prior 20 trading days of realized high-turnover exits roll forward. No future or same-day labels. No refit or threshold change. Require exact S0 development NAV prefixes for both.",
            "gates": "Use the prior economic contract. Full gains Sharpe >=0.05, CAGR >=0.01, terminal NAV >=1%, drawdown slack 0.02, positive excess cumulative gain excluding 2024/25. Sharpe and CAGR must improve in holdout and S1-S5, stress drawdown slack 0.02. DSR5 >=0.95 using locked dev dispersion; 188 sensitivity only. Paired 20 sessions, 5000 draws, seed 41017.",
            "fresh_validation": False,
            "AUTO_PROMOTE": False,
            "PRODUCTION_CONFIG_CHANGED": False,
        },
    )
    print("Approved for historical acceptance only", results["eligible"])


if __name__ == "__main__":
    seal()
