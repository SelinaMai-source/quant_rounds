"""Pre-register every decision and retain hashes of the two prior control accounts."""

from __future__ import annotations

import argparse
import csv
import io
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from core.round40.contract import (
    CANDIDATE_CODE,
    PERIODS,
    ROOT,
    SCENARIOS,
    digest,
    read,
    require,
    save,
    sources,
    verify_archive,
)

from .external import inspect

OUT = ROOT / "result/round42"
PRIVATE = OUT / "private"
MANIFEST = OUT / "frozen_manifest.json"
REGISTRY = OUT / "multiple_testing_registry.csv"
REF, A, B = "R7_REF", "R42_A_P2_SMOOTH_MULTI", "R42_B_STABILITY_RESID"
SLEEVE = "SLEEVE_B_ONLY"
DESIGNS = {
    REF: "reference",
    "P2_HALF": "control",
    "P2_SMOOTH": "control",
    A: "candidate",
    B: "candidate",
    SLEEVE: "diagnostic",
    "R42_C_80_20": "candidate",
    "R42_C_70_30": "candidate",
}
REL = {
    "P2_HALF": ("round40_r7_v1_orthogonal", "round40", "native_receipts", "accounts"),
    "P2_SMOOTH": (
        "round41_r7_v1_rank2_forensics",
        "round41",
        "acceptance_receipts",
        "acceptance",
    ),
}
TRIALS = 246


def control_dir(code):
    work, number, _, folder = REL[code]
    return ROOT.parent / work / "result" / number / "private" / folder / code / "S0"


def controls():
    locked = {}
    for code, (_, number, receipt, _) in REL.items():
        rows = read(ROOT / "result" / number / (receipt + ".json"))
        (row,) = (
            r
            for r in rows
            if r["code"] == code
            and r["scenario"] == "S0"
            and r.get("group", "accounts") == "accounts"
        )
        locked[code] = {}
        for name in ("orders", "trades", "nav"):
            val = digest(control_dir(code) / (name + ".parquet"))
            require(val == row[name + "_sha256"], "Changed research control")
            locked[code][name] = val
    return locked


def registry(ext):
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["trial", "role", "counted_in_dsr", "total_trials"])
    for role, n in [
        ("external_request", ext["requests"]),
        ("external_candidate", ext["candidate_attempts"]),
    ]:
        for i in range(1, n + 1):
            w.writerow([f"{role}_{i:03}", role, 1, TRIALS])
    require(ext["requests"] + ext["candidate_attempts"] + len(DESIGNS) == TRIALS, "Trial count")
    for code, role in DESIGNS.items():
        w.writerow([code, role, 1, TRIALS])
    for code in [*SCENARIOS[1:], "ALLNAN", "SHUFFLE", "FUTURE_PERTURB"]:
        w.writerow([code, "fixed_diagnostic", 0, TRIALS])
    return f.getvalue()


def design(ext):
    base = read(ROOT / "result/round40/frozen_manifest.json")
    require(sources() == base["sha256"], "R7 sources changed")
    require(
        len(ext["factors"]) == 13
        and ext["requests"] == 160
        and ext["candidate_attempts"] == 78,
        "Batch",
    )
    return {
        "parent": "bee3fe46f1e012a1245ece53dc903f8635912826",
        "baseline": CANDIDATE_CODE,
        "alias": "baseline_v1",
        "reference": verify_archive(),
        "periods": PERIODS,
        "last_r7_signal": "2026-06-01",
        "historically_observed_holdout": True,
        "AUTO_PROMOTE": False,
        "PRODUCTION_CONFIG_CHANGED": False,
        "retrain": False,
        "subset_search": False,
        "grid_search": False,
        "fees": "ROUND7_FLAT_5BP",
        "sha256": base["sha256"],
        "snapshot": base["snapshot"],
        "controls": controls(),
        "external": ext,
        "designs": DESIGNS,
        "scenarios": SCENARIOS,
        "trials": TRIALS,
        "registry_sha256": sha256(registry(ext).encode()).hexdigest(),
        "A": [
            "Development only. Mature actual exits of original second slot. Positive event net return < -5%. Orient once by AUC on cross-sectional daily percentile then require oriented AUC > .52 and annual AUC > .50 for at least five of six years.",
            "Maximum absolute mean daily pairwise Spearman vs 14 original features < .50, at least three paired observations on same mature eligible R7 cross section. No single-name daily correlation.",
            "All passers equal-weight oriented daily percentile mean. Empty set BLOCKED. Incomplete signal skips reduction. Same R7 first slot and weight. No replacement.",
            "Same smooth filter. Most recent 252 mature second slots (min 60, strictly earlier exits, freeze at development end). If previous 20 trading days realized top-turnover-quartile mean < 0, scale second by 1 - .7 clip((p-.75)/.25,0,1).",
            "Screening reuses the development years. Their account is descriptive in-sample.",
        ],
        "B": [
            "2018 warm-up. Expanding 2019 to 2023 annual OOF plus final fit through development end. Mature exits only at each cut. Pre-risk score, intercept and OLS calibration to net returns. Standardized residual and external daily percentile columns with training-mean imputation.",
            "100 half-samples without replacement of non-overlapping blocks of 20 trading dates (keep last short block), seed 42042. ElasticNet alpha .03, l1 ratio .7. Selection frequency strictly > .8. Empty final support BLOCKED.",
            "Training-fold Ridge alpha 10, project output off original raw score via linear fit. 95% original + 5% composite percentiles then frozen risk replay. No fold support or no signal uses original. No refitting of either original tree.",
        ],
        "R42_C_CROSS_TRACK_SLEEVE": [
            "Synthetic research sleeve, initial 300000. Every 5 sessions from first date at close, exclude ST, under one year, suspended, locked one-price limits. All 13 values required, equal mean of average increasing percentile ranks. Descending top 40, tie by id. Next open target 1/40 each, no replacement.",
            "Net trades, adjusted fractional units. Sell first, carry blocked sales until next instructions. No opening limit-up buys or limit-down sells. Prorate buys for available cash. Cost 10 bp each side. Mark last available close, definite untradeable delisting written off. Terminal positions marked, partial reductions count separately.",
            "R7 capital shares .80 and .70 reset before each first session of month, drift otherwise, 10 bp per unit transferred one way. Report component exits, no claim of executable joint fills.",
        ],
        "stress": "S0 baseline. S1/S2 additional buy costs 10/20 bp. S3 reject opening upper limits (already applied in independent leg). S4 halve buys for gap >= .07. S5 refuse buys gap >= .09. Same original native rank budgets, no replacement.",
        "placebo": "ALLNAN native reference, independent cash and corresponding mixtures. SHUFFLE same-date joint permutation seed 42042, frozen fits. Reverse sign after 2024-12-31, require identical earlier orders/choices and NAV. No selection on diagnostics.",
        "statistics": "Paired same-day net return circular blocks 20 x 5000 draws. Annualized daily sample Sharpe sqrt(252), calendar CAGR 365.25. DSR skew/Pearson kurtosis, sample dispersion of S0 development daily Sharpes floored at 1/sqrt(n-1). Count requests and candidate attempts separately plus all eight designs even if blocked. Fixed stresses and placebos are diagnostics.",
        "gates": "Full Sharpe delta >=.05, CAGR delta >=.01, DD delta >=-.02, terminal relative gain >=.01, greater compounded return excluding 2024 and 2025. Positive Sharpe and CAGR deltas held out and under each stress against matched R7, stress DD delta >=-.02. DSR >=.95. Review only.",
    }


def register(directory):
    require(
        not MANIFEST.exists()
        and not REGISTRY.exists()
        and not (PRIVATE / "accounts").exists()
        and not (OUT / "development_lock.json").exists(),
        "Already registered or run",
    )
    ext = inspect(directory)
    spec = design(ext)
    spec["registered_utc"] = datetime.now(UTC).isoformat()
    REGISTRY.write_text(registry(ext))
    save(MANIFEST, spec)
    print(digest(MANIFEST), spec["registered_utc"], spec["reference"])


def verify():
    spec = read(MANIFEST)
    require(
        {k: v for k, v in spec.items() if k != "registered_utc"} == design(spec["external"])
        and digest(REGISTRY) == spec["registry_sha256"],
        "Registration drift",
    )
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-factor-dir", type=Path, required=True)
    register(parser.parse_args().external_factor_dir)
