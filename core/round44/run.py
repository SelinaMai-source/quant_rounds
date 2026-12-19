"""Pre-register the full candidate family before any extension or account calculation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import native
from .screen import CUT, HEADS, OUT, PREFIX, WORK, diagnostics, factors, fold, require, sha

LOCK = OUT / "frozen_manifest.json"
REGISTRY = OUT / "multiple_testing_registry.csv"
SEED = 44191


def seal(path, payload):
    if path.exists():
        require(path.read_bytes() == payload, f"Frozen file changed: {path.name}")
    else:
        with path.open("xb") as f:
            f.write(payload)


def trial_register(screen, info):
    records = []

    def add(kind, key, active=False):
        records.append(
            {"kind": kind, "trial": key, "primary_account": active, "family_charge": 1}
        )

    for kind, n in [
        ("upstream_transport", info["transport_attempts"]),
        ("upstream_definition", info["candidate_attempts"]),
    ]:
        for i in range(n):
            add(kind, f"{kind}_{i + 1:03d}")
    add("reference", native.REF, True)
    for row in screen.itertuples():
        add("screen_" + row.pool, row.factor)
        for method in native.METHODS:
            code = f"{row.factor}__{method}"
            add("entry" if row.gate == "PASS" else "screened_out", code, row.gate == "PASS")
            if row.gate == "PASS":
                for mode in native.MODES[1:]:
                    add("control", code + "__" + mode)
    df = pd.DataFrame(records)
    require(df.trial.is_unique, "Repeated test")
    return df


# Original immutable registration. The revision only repairs display columns.
ORIGINAL = "d72f88a35e37e26eec7440f66b87506217517c6c453817a6431dd429e6d30a71"
REVISION = OUT / "summary_revision.json"


def check_summary(before, after):
    keys = [c for c in before if "_rank_ic" not in c]
    require(list(before) == list(after), "Schema changed")
    pd.testing.assert_frame_equal(before[keys], after[keys], check_exact=True)


def verify_revision(lock):
    amendment = json.loads(REVISION.read_bytes())
    require(sha(LOCK) == amendment["original_sha256"] == ORIGINAL, "Changed contract")
    require(
        sha(OUT / "screening_verified.csv") == amendment["summary_sha256"], "Changed summary"
    )
    check_summary(
        pd.read_csv(OUT / "screening.csv"), pd.read_csv(OUT / "screening_verified.csv")
    )
    require(set(amendment["logic"]) == {"screen.py", "run.py"}, "Unexpected logic change")
    return lock["logic"] | amendment["logic"]


def freeze(folder):
    dev, info = factors(folder, PREFIX)
    screens = diagnostics(dev)
    screened = screens["screening"]
    eligible = screened.loc[screened.gate == "PASS", "factor"].tolist()
    register = trial_register(screened, info)
    original = LOCK.exists() and sha(LOCK) == ORIGINAL
    for key, table in screens.items():
        if original and key == "screening":
            key = "screening_verified"
        seal(OUT / (key + ".csv"), table.to_csv(index=False, float_format="%.15g").encode())
    seal(REGISTRY, register.to_csv(index=False).encode())
    doc = {
        "reference": "R7_FS01122_DUAL90_10_CLEAN",
        "fees": "ROUND7_FLAT_5BP",
        "thresholds": [0.32333333333333336, 0.5993333333333334],
        "ten_weight": 0.90,
        "top2": [0.30, 0.10],
        "original_features": {h.name: list(h.features) for h in HEADS.values()},
        "seeds": list(native.SEEDS),
        "development": ["2018-01-02", "2023-12-29"],
        "stages": native.STAGES,
        "stress": native.FEES,
        "candidates": list(dev),
        "admitted": eligible,
        "methods": list(native.METHODS),
        "composites": [],
        "gate": {
            "max_abs_daily_mean_spearman_lt": 0.65,
            "head_pair_win_gt": 0.5,
            "positive_years_gte": 4,
            "orientation": "3 prior calendar years, mature labels only. Per-head centered ranks, projection lstsq rcond 1e-10, slope denominator +0.01N.",
            "evaluation": "Ten realized net, ranks 1..5 before risk. Pool all unequal outcome pairs. Forecast ties score half. Missing histories and flat dates abstain. Fixed 90/10 weighted normalized residuals. Ranks 2 vs 3 reported separately.",
            "diagnostics": "Raw partial and oriented annual RankIC for both heads, no post hoc filters.",
            "maturity": "Signal before Dec 29 with opening known. Exit no later than Dec 29. Missing years never count as positive.",
        },
        "residual": "Per-head daily std(ddof=1) to 0.02 clipped +/-0.06 on eligible keys. Missing values contribute zero.",
        "controls": {
            "ALLNAN": "empty added column including fit",
            "SHUFFLE": "permute observed values per date and feature",
            "FUTURE": "perturb every observed suffix after 2023-12-29",
            "seed": SEED,
        },
        "inference": {
            "primary": "One-sided HAC(20) mean paired log growth, Holm across both stages. Centered Sharpe bootstrap Holm separate.",
            "secondary": "Circular paired 20-session blocks, 5000 draws, seed 44017. Annual cash resets. Absolute DSR with daily Sharpe dispersion floored at 1/sqrt(n-1).",
            "family_size": len(register),
            "holm_size": 2 * len(register),
            "untested_p": 1,
            "interpretation": "Upstream transports, all initial/repaired definitions, screens, planned four-way entries, controls and reference counted conservatively. Repeated stress scenarios and slices are diagnostics.",
            "decision": "Require higher Sharpe and CAGR in each stage, growth Holm <0.05 and DSR >=0.95 in both, no lower Sharpe at S1-S3, at least 5 of 8 annual wins and a positive extension delta. Otherwise retain reference.",
        },
        "upstream": dict(
            manifest_sha256=sha(folder / "manifest.json"),
            **{
                k: info[k]
                for k in ["frozen_digest", "slots", "candidate_attempts", "transport_attempts"]
            },
        ),
        "development_overlap": info["overlap"],
        "inputs": {
            p.name: sha(p)
            for p in [
                WORK / "features_dev.parquet",
                OUT / "data_source_inventory.json",
                REGISTRY,
                *[OUT / (k + ".csv") for k in screens],
            ]
        },
        "logic": {
            k: sha(Path(__file__).with_name(k))
            for k in ("features.py", "screen.py", "native.py", "stats.py", "run.py")
        },
        "PRODUCTION_CONFIG_CHANGED": False,
        "AUTO_PROMOTE": False,
    }
    if original:
        registered = json.loads(LOCK.read_bytes())
        patch = {k: doc["logic"][k] for k in ("screen.py", "run.py")}
        require(
            registered | {"logic": registered["logic"] | patch} == json.loads(json.dumps(doc)),
            "Outside summary revision",
        )
        check_summary(
            pd.read_csv(OUT / "screening.csv"), pd.read_csv(OUT / "screening_verified.csv")
        )
        amendment = {
            "original_sha256": ORIGINAL,
            "original_commit": "87bcce7816c4ea59131acd0356df4f544439656b",
            "summary_sha256": sha(OUT / "screening_verified.csv"),
            "logic": patch,
            "reason": "Use the head column by key to aggregate the locked annual IC file. All non-IC fields, gates, hypotheses and inputs must match exactly.",
        }
        seal(REVISION, (json.dumps(amendment, indent=2, sort_keys=True) + "\n").encode())
        verify_revision(registered)
        print("Verified summary", sha(REVISION), eligible, flush=True)
        return
    seal(
        LOCK,
        (
            json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            + "\n"
        ).encode(),
    )
    print("Frozen", sha(LOCK), eligible, "family", len(register), flush=True)


def transform(raw, mode):
    z = raw.copy()
    if mode == "ALLNAN":
        z[:] = np.nan
    elif mode == "SHUFFLE":
        rng = np.random.default_rng(SEED)
        for key in z:
            values = raw[key].to_numpy(copy=True)
            for positions in raw.groupby(level=0).indices.values():
                good = positions[np.isfinite(values[positions])]
                values[good] = rng.permutation(values[good])
            z[key] = values
    elif mode == "FUTURE":
        tail = z.index.get_level_values(0) > PREFIX
        z.loc[tail] = -1.73 * z.loc[tail] + 0.91
    else:
        require(mode == "S0", "Unknown control")
    return z


def accounts(folder, workers):
    lock = json.loads(LOCK.read_bytes())
    require(
        sha(folder / "manifest.json") == lock["upstream"]["manifest_sha256"], "Export changed"
    )
    for k, value in lock["inputs"].items():
        root = WORK if k.endswith(".parquet") else OUT
        require(sha(root / k) == value, "Frozen inputs changed")
    logic = verify_revision(lock) if sha(LOCK) == ORIGINAL else lock["logic"]
    for k, value in logic.items():
        require(sha(Path(__file__).with_name(k)) == value, "Registered logic changed")
    raw, transfer = factors(folder, CUT)
    dev, _ = factors(folder, PREFIX)
    pd.testing.assert_frame_equal(
        raw.loc[raw.index.get_level_values(0) <= PREFIX], dev, check_exact=True
    )
    require(list(raw) == lock["candidates"], "Changed panel columns")
    by_mode = {}
    audit = {"overlap": transfer["overlap"]}
    private = WORK / "accounts"
    for mode in native.MODES:
        z = transform(raw[lock["admitted"]], mode)
        print("Preparing", mode, list(z), flush=True)
        deltas = {k: fold(h, z, CUT)[0] for k, h in HEADS.items()}
        by_mode[mode] = native.run(z, deltas, private, mode=mode, workers=workers)
        receipt = json.loads((private / mode / "run.json").read_bytes())
        audit[mode] = {
            k: receipt[k]
            for k in [
                "domain",
                "registered_factors",
                "unique_seed_models",
                "verified_cash_accounts",
                "forecast_label_access",
                "baseline_tied_to_archived_nav_trades_costs",
                "prefix_verified_through",
                "blank_model_parity_verified",
            ]
        }
        audit[mode]["receipt_sha256"] = sha(private / mode / "run.json")
        print(mode, audit[mode]["verified_cash_accounts"], flush=True)
    audit["full_panel_sha256"] = sha(WORK / "features_full.parquet")
    (OUT / "account_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    from . import stats

    stats.run(by_mode["S0"], by_mode["SHUFFLE"], OUT, lock["inference"]["family_size"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["freeze", "accounts"])
    parser.add_argument("--external-factor-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.step == "freeze":
        freeze(args.external_factor_dir)
    else:
        accounts(args.external_factor_dir, args.workers)
