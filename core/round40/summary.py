"""Consolidate public summary rows without publishing orders or price series."""

from __future__ import annotations

import pandas as pd

from .contract import CODES, OUT, digest, read, require, save


def summary():
    def rows(stem):
        return pd.read_csv(OUT / (stem + ".csv"))

    m = rows("metrics").set_index(["code", "scenario", "period"], verify_integrity=True)
    paired = rows("paired_bootstrap").set_index(["code", "period"], verify_integrity=True)
    dsr = rows("deflated_sharpe").set_index(["code", "period"], verify_integrity=True)
    gates = rows("economic_gates").set_index("code", verify_integrity=True)
    result = []
    for c in CODES:
        x = m.loc[c, "S0", "full"]
        h = m.loc[c, "S0", "holdout"]
        p = paired.loc[c, "full"]
        result.append(
            {
                "code": c,
                "sharpe": x.sharpe,
                "cagr": x.cagr,
                "max_drawdown": x.max_drawdown,
                "holdout_sharpe": h.sharpe,
                "holdout_cagr": h.cagr,
                "delta_sharpe": p.sharpe_delta,
                "ci_low": p.sharpe_delta_low,
                "ci_high": p.sharpe_delta_high,
                "S3_sharpe": m.loc[(c, "S3", "full"), "sharpe"],
                "S4_sharpe": m.loc[(c, "S4", "full"), "sharpe"],
                "dsr_8": dsr.loc[(c, "full"), "dsr_8"],
                "status": gates.loc[c, "status"],
            }
        )
    return pd.DataFrame(result)


def main():
    record = read(OUT / "stats.json")
    require(
        record["integrity_pass"]
        and all(digest(OUT / f) == sha for f, sha in record["tables_sha256"].items()),
        "Statistics changed",
    )
    checks = read(OUT / "checks.json")
    require(
        checks["allnan_nav_exact"]
        and checks["rank1_target_verified"]
        and read(OUT / "ordering_checks.json")["pre_2024_invariant"],
        "Control failure",
    )
    frame = summary()
    frame.to_csv(OUT / "candidate_summary.csv", index=False)
    record["checks"] = checks
    record["scope"] = (
        "Frozen ranking and target weights. Realized quantities depend on equity and cash. Fixed-lot diagnostics excluded from decisions."
    )
    record["fixed_lots_self_financing"] = {
        k: v["self_financing"] for k, v in read(OUT / "fixed_lots.json")["cases"].items()
    }
    record["evidence_sha256"] = {
        p.name: digest(p)
        for p in sorted(OUT.iterdir())
        if p.suffix in (".json", ".csv") and p.name != "decision.json"
    }
    save(OUT / "decision.json", record)
    for v in frame.itertuples():
        interval = (
            "—"
            if v.code == "R7_REF"
            else f"{v.delta_sharpe:+.3f} [{v.ci_low:+.3f}, {v.ci_high:+.3f}]"
        )
        status = {"REFERENCE": "对照", "FAIL": "未过", "PASS": "通过"}[v.status]
        print(
            f"| {v.code} | {v.sharpe:.3f} | {v.cagr:.2%} | {v.max_drawdown:.2%} | {v.holdout_sharpe:.3f} | {v.holdout_cagr:.2%} | {interval} | {v.S3_sharpe:.3f} / {v.S4_sharpe:.3f} | {v.dsr_8:.4f} | {status} |"
        )


if __name__ == "__main__":
    main()
