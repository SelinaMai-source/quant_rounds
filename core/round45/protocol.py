"""Closed design. The lock and registry must exist before any book can run."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.round44 import native as n
from core.round44 import screen
from core.round44.native import CUT, PREFIX, REF, REPO, require
from core.round44.screen import sha

OUT = REPO / "result/round45"
WORK = OUT / "private"
OLD = REPO.parent / "round44_r7_v1_intraday_pure_factors/result/round44/private"
LOCK = OUT / "frozen_manifest.json"
REG = OUT / "multiple_testing_registry.csv"
LOCAL = [
    "fb_open_count",
    "fb_after_seal_amt_ratio",
    "fb_close_to_vwap",
    "ind_seal_time_rank",
    "ind_has_high_board",
]
EXT = ["ext_464a1a594ff43de4", "ext_cd14d55cc4b2e087"]
RAW_SHA = "cb2b95a0ccc119725077801fa0bb55ffa31092382481ced741be08e9f9a8f5b8"
RES = "RESID_LINEAR"
WEIGHTS = {"R45_HF_W05": 0.05, "R45_HF_W10": 0.10}
RS = [44191, *range(45002, 45051)]
HS = list(range(45101, 45111))
SEEDS = {RES: RS, **dict.fromkeys(WEIGHTS, HS)}
PROBES = ("ALLNAN", "FUTURE")


def nulls(code):
    return [f"{code}_N{i:02d}" for i in range(1, len(SEEDS[code]) + 1)]


def registry():
    rows = [
        (REF, "baseline", REF, "", "full"),
        ("ORDINAL_REF", "order_identity", REF, "", "diagnostic"),
    ]
    for code, seeds in SEEDS.items():
        for key, seed in zip([code] + nulls(code), [""] + seeds, strict=True):
            role = "permutation" if seed else ("replication" if code == RES else "candidate")
            rows += [
                (key, role, code, seed, "full"),
                (key + "_FIX", "fixed", code, seed, "diagnostic"),
            ]
            if code == RES:
                rows += [
                    (key + "_TIE", "within_head_ties", code, seed, "diagnostic"),
                    (key + "_FUSED", "fused_ties", code, seed, "diagnostic"),
                ]
        rows += [(code + "_" + probe, probe, code, "", "control") for probe in PROBES]
    df = pd.DataFrame(rows, columns=["code", "role", "base", "seed", "schedule"])
    require(df.code.is_unique, "Duplicate registration")
    return df


def tasks():
    for row in registry().itertuples():
        for stage in n.STAGES:
            if stage.startswith("reset_") and not (
                row.schedule == "full"
                or (stage == "reset_2025" and row.schedule == "diagnostic")
            ):
                continue
            for fee in n.FEES:
                if fee == "S0" or (row.schedule == "full" and not stage.startswith("reset_")):
                    yield stage, fee, row.code


def panel(folder):
    prior = n.read(REPO / "result/round44/frozen_manifest.json")
    require(
        sha(folder / "manifest.json") == prior["upstream"]["manifest_sha256"], "Wrong export"
    )
    ext, meta = screen.external(folder, CUT)
    path = OLD / "features_full.parquet"
    require(sha(path) == RAW_SHA, "Wrong minute vintage")
    base = pd.read_parquet(path, columns=n.SIG + LOCAL).rename(
        columns={"signal_date": "trade_date"}
    )
    require(base.trade_date.max() <= CUT, "Wrong market cutoff")
    base = base.loc[base.trade_date >= screen.START].set_index(n.KEYS).sort_index()
    raw = base.join(ext[EXT], validate="one_to_one").astype(float)
    require(raw.index.is_unique and not np.isinf(raw).to_numpy().any(), "Corrupt features")
    dev = OLD / "features_dev.parquet"
    require(sha(dev) == prior["inputs"][dev.name], "Wrong development snapshot")
    historic = pd.read_parquet(dev, columns=n.SIG + LOCAL).rename(
        columns={"signal_date": "trade_date"}
    )
    historic = (
        historic[historic.trade_date >= screen.START]
        .set_index(n.KEYS)
        .sort_index()
        .astype(float)
    )
    pd.testing.assert_frame_equal(base.loc[:PREFIX].astype(float), historic, check_exact=True)
    return raw, {
        entry["id"]: entry["sha256"] for entry in meta["files"] if "ext_" + entry["id"] in EXT
    }


def seal(file, data):
    if file.exists():
        require(file.read_bytes() == data, f"Registration changed: {file.name}")
    else:
        with file.open("xb") as out:
            out.write(data)


def freeze(folder):
    WORK.mkdir(parents=True, exist_ok=True)
    raw, hashes = panel(folder)
    seal(REG, registry().to_csv(index=False).encode())
    design = {
        "parent": "8146efbae6da7622d391a4994aa1ead656246a3e",
        "reference": "R7_FS01122_DUAL90_10_CLEAN",
        "fees": "ROUND7_FLAT_5BP",
        "PRODUCTION_CONFIG_CHANGED": False,
        "AUTO_PROMOTE": False,
        "LLM_CALLS": 0,
        "stages": n.STAGES,
        "carry_slices": {"dev": [2018, 2023], "holdout": [2024, 2025]},
        "prior_observation": "Both stages previously inspected. No untouched out-of-sample claim.",
        "stress": n.FEES,
        "registry_sha256": sha(REG),
        "books": len(list(tasks())),
        "book_schedule": "Full: all fees both stages plus S0 annual resets. Diagnostic: S0 both stages and reset_2025. Control: S0 both stages.",
        "data_version": n._check_sources(),
        "local_sha256": RAW_SHA,
        "manifest_sha256": sha(folder / "manifest.json"),
        "external_sha256": hashes,
        "features": list(raw),
        "coverage_2018_on": raw.loc["2018":].notna().mean().to_dict(),
        "frozen_heads": "Archived Ten13 and Five14 scores, original masks, eligibility and native tie policy.",
        "residual": {
            "column": LOCAL[0],
            "protocol": "R44 screen.fold + native._overlay for each head. Refit after permuting all finite daily values including historical training. Seed 44191 repeats the earlier control.",
            "seeds": RS,
        },
        "attribution": {
            "order": "B=R7. T=break only exact ties within each raw head by the corresponding corrected score, then fuse original weights. F=full corrected order. Both use B daily sizing. N=full native. Report T-B, F-T, N-F on arithmetic returns. Conditional decomposition, interactions allocated to later steps.",
            "alternate": "Also replay only exact fused R7 ties ordered by corrected fusion. Ordinal control must reproduce R7 value for value.",
            "dates": "2025 carry and reset, 2026 fresh partial year, whole stage 1. Compare same paths for all 50 nulls.",
        },
        "third_head": {
            "columns": LOCAL + EXT,
            "target": "label_exit_rule_net",
            "rolling_years": 3,
            "max_depth": 2,
            "seeds": list(n.SEEDS),
            "training": "Ten mature rows before Jan 1, no 2026 labels. Earlier missing inputs stay missing. Five seed ensemble ranks.",
            "blend": "Daily average-tie percentiles after original eligibility. Ten/Five/HF weights 85/10/5 and 80/10/10. All missing reverts exactly to base.",
            "weights": WEIGHTS,
            "shuffle": "Permute eligible daily HF scores before blending. Shared seeds across weights.",
            "null_seeds": HS,
        },
        "controls": "ALLNAN exact R7 NAV. FUTURE modifies inputs after 2023-12-29 by -1.73*x+0.91, refit and compare prefixes. Check shuffled distributions.",
        "inference": {
            "primary": "S0 daily paired log growth HAC(20), one-sided Holm across both stages and all 73 non-reference full codes. Separate Holm on centered paired Sharpe bootstrap.",
            "family": 73,
            "holm": 146,
            "padded_trials": 302,
            "dsr": "Absolute DSR as R44, report additional +229 prior trials.",
            "permutations": "Percent strictly lower Sharpe, worst tied rank, p=(1+#null>=observed)/(1+n). No reselection.",
            "bootstrap": {"draws": 5000, "circular_block": 20, "seed": 44017},
            "decision": "For each HF require positive Sharpe and CAGR increments, growth Holm p<0.05 and DSR>=0.95 both stages, no S1-S3 Sharpe loss, at least 5/8 reset wins, positive 2026 increment. Also require both native and fixed Sharpe above null median both stages. No automatic promotion. Ten nulls cannot establish 5% randomization significance.",
        },
    }
    seal(LOCK, (json.dumps(design, sort_keys=True, indent=2) + "\n").encode())
    print("Frozen", sha(LOCK), design["books"], design["coverage_2018_on"])
    return raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-factor-dir", required=True, type=Path)
    freeze(parser.parse_args().external_factor_dir)
