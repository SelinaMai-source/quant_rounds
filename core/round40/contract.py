"""Read-only Round 7 anchor, registration, and input fingerprints."""

from __future__ import annotations

import argparse
import csv
import io
import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from core.paths import PROJECT_ROOT as ROOT
from core.paths import STOCK_SRC
from core.round7.contract import CANDIDATE_CODE, MARKET_CONTEXT, TEN_PANEL
from core.stock_readonly import sha256_file as digest

OUT = ROOT / "result/round40"
PRIVATE = OUT / "private"
R7 = ROOT / "result/round7"
ARCHIVE = R7 / CANDIDATE_CODE
ALPHA = R7 / "predictions/dual90_10_gap_floor/predictions.parquet"
RISK = R7 / "predictions/clean_risk/predictions.parquet"
PANEL = TEN_PANEL / "candidate_panel.parquet"
KEY = ["signal_date", "instrument_id"]
COL = KEY + ["score", "allocation_multiplier"]
CODES = [
    "R7_REF",
    "P1_W05",
    "P1_W10",
    "P2_HALF",
    "P2_SKIP",
    "SLEEVE_B_ONLY",
    "P3_80_20",
    "P3_70_30",
]
SCENARIOS = [f"S{i}" for i in range(6)]
FACTORS = ["cd3ec38b", "c5647e97", "295ee002"]
PERIODS = {
    "full": ["2018-01-02", "2026-07-24"],
    "dev": ["2018-01-02", "2023-12-29"],
    "holdout": ["2024-01-01", "2026-07-24"],
}
MANIFEST = OUT / "frozen_manifest.json"
REGISTRY = OUT / "multiple_testing_registry.csv"
SHA = "44a9c3b59fa57e01b8b918b3601613b6aade1e4b"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=str) + "\n"
    )


def verify_archive():
    ref = read(R7 / "conclusion.json")
    require(
        ref["candidate"] == CANDIDATE_CODE == "R7_FS01122_DUAL90_10_CLEAN"
        and all(ref["technical_acceptance"].values()),
        "Invalid R7 reference",
    )
    nav = (
        pd.read_parquet(ARCHIVE / "nav.parquet")
        .set_index("trade_date", verify_integrity=True)
        .total_asset
    )
    trades = pd.read_parquet(ARCHIVE / "trades.parquet")
    require(
        len(nav) == 2076
        and nav.iloc[0] == 300000
        and nav.index.is_monotonic_increasing
        and nav.index[[0, -1]].tolist() == list(pd.to_datetime(PERIODS["full"])),
        "R7 timeline",
    )
    daily = nav.pct_change(fill_method=None).iloc[1:]
    metrics = {
        "sharpe_zero_rate": daily.mean() / daily.std(ddof=1) * np.sqrt(252),
        "annualized_return": (nav.iloc[-1] / nav.iloc[0])
        ** (365.25 / (nav.index[-1] - nav.index[0]).days)
        - 1,
        "max_drawdown": (nav / nav.cummax() - 1).min(),
        "completed_trades": len(trades),
        "trade_win_rate": trades.ret.gt(0).mean(),
    }
    for k, v in metrics.items():
        require(abs(ref["performance"][k] - v) < 1e-12, f"R7 {k}")
    require(len(trades) == 2158 and not trades.duplicated(KEY).any(), "R7 fills")
    hist = read(RISK.with_name("report.json"))
    for path, field in (
        (ALPHA, "source"),
        (RISK, "output"),
        (PANEL, "candidate_panel"),
        (MARKET_CONTEXT, "market_context"),
    ):
        require(digest(path) == hist[field + "_sha256"], field)
    return metrics


def sources():
    paths = [
        ROOT / "core/local_executor.py",
        ROOT / "core/stock_readonly.py",
        *sorted((ROOT / "core/round7").glob("*.py")),
        R7 / "conclusion.json",
        RISK,
        RISK.with_name("report.json"),
        ALPHA,
        ARCHIVE / "nav.parquet",
        ARCHIVE / "trades.parquet",
        ARCHIVE / "report.json",
        *(R7 / f"models/{h}/predictions.parquet" for h in ("five", "ten")),
    ]
    return {
        **{str(p.relative_to(ROOT)): digest(p) for p in paths},
        "stock_executor": digest(STOCK_SRC / "first_board_hermes/fixed_sleeve_backtest.py"),
        "market_context": digest(MARKET_CONTEXT),
        "candidate_panel": digest(PANEL),
    }


def registry():
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["code", "role", "design", "dsr_trials"])
    for code, design in zip(
        CODES,
        [
            "frozen native",
            "rank blend 5%",
            "rank blend 10%",
            "second half above q75",
            "second skip above q80",
            "independent close rank",
            "monthly 80/20",
            "monthly 70/30",
        ],
        strict=True,
    ):
        role = {"R7_REF": "reference", "SLEEVE_B_ONLY": "diagnostic"}.get(code, "candidate")
        w.writerow([code, role, design, 8])
    return f.getvalue()


def register(directory):
    require(not MANIFEST.exists() and not REGISTRY.exists(), "Registration already exists")
    require(not PRIVATE.exists(), "Registration must precede accounts")
    metrics = verify_archive()
    selected = {}
    for key in FACTORS:
        group = directory / ("structure" if key == FACTORS[0] else "risk")
        require(
            not group.resolve().is_relative_to(ROOT) and not group.is_symlink(), "External only"
        )
        (row,) = [r for r in read(group / "manifest.json") if r["factor_id"].startswith(key)]
        file = group / (row["factor_id"] + ".parquet")
        require(
            file.parent == group
            and not file.is_symlink()
            and not (file.stat().st_mode & 0o222)
            and digest(file) == row["sha256"],
            "Invalid source",
        )
        selected[key] = {
            "factor_id": row["factor_id"],
            "sha256": row["sha256"],
            "direction": 1,
            "manifest_sha256": digest(group / "manifest.json"),
        }
    reg = registry()
    spec = {
        "registered_utc": datetime.now(UTC).isoformat(),
        "parent_commit": SHA,
        "baseline": CANDIDATE_CODE,
        "reference": metrics,
        "periods": PERIODS,
        "signal_end": "2026-06-01",
        "scenarios": SCENARIOS,
        "codes": CODES,
        "fees": "ROUND7_FLAT_5BP",
        "AUTO_PROMOTE": False,
        "PRODUCTION_CONFIG_CHANGED": False,
        "retrain": False,
        "historically_observed_holdout": True,
        "registry_sha256": sha256(reg.encode()).hexdigest(),
        "sha256": sources(),
        "external": selected,
        "selection": "User-specified 3 positive signals. Verify max absolute mean daily rank corr < .50 and positive residual IC in at least 5 development years. No holdout tuning.",
        "P1": "On D+1 auction-eligible R7 names, mean of three ascending average pct ranks, R7 pct rank weights 95/90%, external 5/10%. Reorder eligible slots only. Missing and untradable names retain slots. Tie by id. Recalculate clean risk at locked thresholds per ranking.",
        "P2": "Original top two only. Preserve #1 selection and NAV weight exactly. No replacement. Inverse percentile of each risk input, equal mean, complete pairs only. Previous 252 mature development second slots, minimum 60. Actual exit strictly before signal date, through 2023-12-29. Freeze in holdout. Linear q75 and q80, strict exceedance, half or omit respectively. No additional gap condition. Audit realized cash and lot effects separately.",
        "B": "Full day-D candidate panel, only complete three-signal rows, equal ascending average pct rank, top two using id ties. No learned scores, gap filter or auction risk. Native 30/10 with unit multiplier. Per-date complete feed outage routes to R7 for availability control only.",
        "P3": "Capital-level linked daily returns. Monthly reset before first session from prior close, weights 80/20 and 70/30, drift within month. Same initial 300000, no transfer friction beyond leg costs. Trade statistics aggregate both leg exit records including overlaps.",
        "execution": "S0 native. S1/S2 add 10/20 bp to buys. S3 reject opening limits. S4 halve target on gap >=7%. S5 reject gap >=9%. No replacement or promotion. If #1 blocked keep #2 budget by multiplying surviving weight by 1/3. Gaps D+1 open over D close minus one.",
        "controls": "S0 native all six legs plus both capital blends. ALLNAN full daily NAV equality. SHUFFLE joint within-date permutation, seed 40018, no change to training, timing or date marginals. Future perturbation must leave pre-2024 orders unchanged. No optimization against placebo returns.",
        "statistics": "252 day sample Sharpe, 365.25 calendar CAGR. Paired circular blocks of 20 sessions, 5000 draws, seed 40017. DSR cross-sectional daily Sharpe dispersion for 8 registered trials including reference and B. 188 sensitivity only. Controls and stress are fixed diagnostics.",
        "gates": "Full Sharpe gain >=0.05, CAGR gain >=0.01, relative terminal NAV gain >=0.01, drawdown deterioration <=0.02, cumulative return advantage outside 2024 and 2025. Holdout and each S1..5 must improve both Sharpe and CAGR. Stress DD slack 0.02. DSR8 >=0.95. B diagnostic only. No automatic promotion.",
        "snapshot": {
            k: read(ARCHIVE / "report.json")[k] for k in ("snapshot_id", "snapshot_fingerprint")
        },
    }
    REGISTRY.write_text(reg)
    save(MANIFEST, spec)
    print(digest(MANIFEST), metrics)


def verify():
    m = read(MANIFEST)
    require(
        m["baseline"] == CANDIDATE_CODE
        and m["codes"] == CODES
        and m["periods"] == PERIODS
        and m["scenarios"] == SCENARIOS
        and not m["AUTO_PROMOTE"]
        and not m["PRODUCTION_CONFIG_CHANGED"],
        "Design mismatch",
    )
    require(
        REGISTRY.read_text() == registry() and digest(REGISTRY) == m["registry_sha256"],
        "Registry mismatch",
    )
    require(sources() == m["sha256"], "Inputs changed")
    verify_archive()
    return m


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-factor-dir", type=Path, required=True)
    register(parser.parse_args().external_factor_dir)
