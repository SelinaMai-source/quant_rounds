"""Account receipt verification and end-of-study audit. No ranking or fitting here."""

from __future__ import annotations

import pandas as pd

from core.round40.contract import ROOT, SCENARIOS, digest, read, require, save

from . import stats
from .registry import OUT, PRIVATE, REF, REL, SLEEVE, TRIALS, A, B, verify
from .run import LOCK, authorize


def membership(root, plans):
    require(set(plans) == {A, B}, "Missing release record")
    ready = []
    for code, plan in plans.items():
        require(
            plan["status"] == ("READY" if plan["selected"] else "BLOCKED"),
            "Inconsistent support",
        )
        if plan["status"] == "READY":
            ready.append(code)
    expected = {c: set(SCENARIOS) for c in (REF, *REL)}
    for c in ready:
        expected[c] = {*SCENARIOS, "ALLNAN", "SHUFFLE", "FUTURE"}
    expected[SLEEVE] = {*SCENARIOS, "ALLNAN", "SHUFFLE"}
    require({d.name for d in root.iterdir()} == set(expected), "Account set differs from lock")
    for c, scenarios in expected.items():
        path = root / c
        require(
            not path.is_symlink() and {x.name for x in path.iterdir()} == scenarios,
            "Missing or extra scenario",
        )
    return expected


def preflight():
    spec = verify()
    lock = authorize()
    root = PRIVATE / "accounts"
    expected = membership(root, lock["plans"])
    native = read(OUT / "native_receipts.json")
    sleeve = read(OUT / "sleeve_audit.json")
    checks = read(OUT / "native_checks.json")
    require(
        sleeve["future"]["passed"] and set(sleeve["scenarios"]) == expected[SLEEVE],
        "Sleeve control",
    )
    require(
        len(native) == sum(len(v) for k, v in expected.items() if k != SLEEVE), "Receipt count"
    )
    receipts = {(r["code"], r["scenario"]): r for r in native}
    receipts.update({(SLEEVE, s): r for s, r in sleeve["scenarios"].items()})
    require(
        set(receipts) == {(k, s) for k, scenarios in expected.items() for s in scenarios},
        "Missing receipt",
    )
    for (c, s), row in receipts.items():
        folder = root / c / s
        require(not folder.is_symlink(), "Linked account")
        if c != SLEEVE:
            require(
                row["accounting_verified"]
                and row["sell_tax_bps"] == 5
                and row["extra_buy_bps"] == {"S1": 10, "S2": 20}.get(s, 0),
                "Accounting or costs",
            )
            if s == "ALLNAN" or (s == "S0" and c in (REF, *REL)):
                require(row["archive_match"], "Reference mismatch")
            if s == "FUTURE":
                require(
                    checks[c]["unchanged_nav_days"] == sleeve["future"]["identical_nav_days"],
                    "Future mismatch",
                )
        else:
            require(
                row["minimum_cash"] >= 0
                and row["buy_bps"] == {"S1": 20, "S2": 30}.get(s, 10)
                and row["sell_bps"] == 10,
                "Sleeve accounting or costs",
            )
        for name in ["nav", "trades"] if c == SLEEVE else ["nav", "trades", "orders"]:
            path = folder / (name + ".parquet")
            require(
                not path.is_symlink() and digest(path) == row[name + "_sha256"],
                "Changed ledger",
            )
    require(stats.TRIALS == spec["trials"] == TRIALS, "DSR trial count mismatch")
    return lock


def main():
    lock = preflight()
    result = stats.run(OUT)
    require(
        set(result["blocked"])
        == {k for k, v in lock["plans"].items() if v["status"] == "BLOCKED"},
        "Missing account",
    )
    for c in result["blocked"]:
        result["designs"][c]["reason"] = "No signals passed the fixed development rule."
    require(preflight() == lock, "Account drift")
    reference = result["designs"][REF]["full"]
    require(
        abs(reference["sharpe"] - 1.6684780129023091) < 1e-12
        and reference["completed_trades"] == 2158,
        "R7 drift",
    )
    corr = pd.read_csv(OUT / "correlations.csv")
    result["sleeve_correlation"] = (
        corr[(corr.code_a == REF) & (corr.code_b == SLEEVE)]
        .set_index("period")
        .pearson.to_dict()
    )
    result["development_lock_sha256"] = digest(LOCK)
    result["audit_sha256"] = {
        p.name: digest(p)
        for p in OUT.iterdir()
        if p.suffix in (".json", ".csv") and p.name != "decision.json"
    }
    result["implementation_at_acceptance"] = {
        str(path.relative_to(ROOT)): digest(path)
        for number in (40, 41, 42)
        for path in sorted((ROOT / f"core/round{number}").glob("*.py"))
        if not path.name.startswith("test_")
    }
    save(OUT / "decision.json", result)
    print(result["decision"], result["sleeve_correlation"])
    for c, r in result["designs"].items():
        print(
            c,
            r["status"],
            *[
                round(r["full"][k], 5)
                for k in ("sharpe", "cagr", "max_drawdown", "dsr_246")
                if "full" in r
            ],
        )


if __name__ == "__main__":
    main()
