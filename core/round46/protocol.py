"""Four registered candidates, immutable input identities and no account selection."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from core.round44 import native as n
from core.round44 import screen
from core.round44.native import CUT, PREFIX, REF, REPO, require
from core.round44.screen import sha
from core.round45.protocol import OLD, RAW_SHA, seal

OUT = REPO / "result/round46"
WORK = OUT / "private"
REG = OUT / "multiple_testing_registry.csv"
LOCK = OUT / "frozen_manifest.json"
OPEN = "fb_open_count"
EXT = "ext_464a1a594ff43de4"
HHI = "hhi_pre20"
FEATURES = [OPEN, EXT, HHI]
HF = {"R46_PURE2_HF_W03": (0.87, 0.10, 0.03), "R46_PURE2_HF_W05": (0.85, 0.10, 0.05)}
PAIR = "R46_RESID_OPEN_HHI"
RIDGE = "R46_RESID_RIDGE3"
NAMES = [*HF, PAIR, RIDGE]
GROUPS = {"hf": list(HF), "pair": [PAIR], "ridge": [RIDGE]}
SEEDS = list(range(46001, 46051))
PROBES = ["ALLNAN", "FUTURE"]


def nulls(code):
    return [f"{code}_N{i:02d}" for i in range(1, len(SEEDS) + 1)]


def registry():
    rows = [(REF, "reference", "hf", REF, "", "full", False)]
    for group, names in GROUPS.items():
        for owner in names:
            for code, seed in zip([owner, *nulls(owner)], ["", *SEEDS], strict=True):
                rows.append(
                    (
                        code,
                        "permutation" if seed else "candidate",
                        group,
                        owner,
                        seed,
                        "paired" if seed else "full",
                        True,
                    )
                )
                rows.append((code + "_FIX", "fixed", group, owner, seed, "paired", False))
            rows.extend(
                (owner + "_" + mode, mode, group, owner, "", "paired", False) for mode in PROBES
            )
    df = pd.DataFrame(
        rows, columns=["code", "role", "group", "base", "seed", "schedule", "tested"]
    )
    require(df.code.is_unique and df.tested.sum() == 204, "Changed test family")
    return df


def tasks(group=None):
    for row in registry().itertuples():
        if group is not None and row.group != group:
            continue
        for stage in n.STAGES:
            if stage.startswith("reset_") and row.schedule != "full":
                continue
            for fee in n.FEES:
                if fee == "S0" or (row.schedule == "full" and not stage.startswith("reset_")):
                    yield stage, fee, row.code


def external(folder):
    """Authenticate the manifest against the pinned archive. Read just one value file."""
    trusted = n.read(REPO / "result/round44/frozen_manifest.json")["upstream"][
        "manifest_sha256"
    ]
    require(
        folder.is_dir()
        and not folder.is_symlink()
        and not (folder.stat().st_mode & 0o222)
        and not folder.resolve().is_relative_to(REPO),
        "Unsealed or internal folder",
    )
    manifest = folder / "manifest.json"
    screen.readonly(manifest)
    require(sha(manifest) == trusted, "Wrong external snapshot")
    info = n.read(manifest)
    name = EXT.removeprefix("ext_")
    entries = [r for r in info["files"] if r["id"] == name]
    require(len(entries) == 1 and entries[0]["file"] == name + ".parquet", "Wrong factor ID")
    spec = entries[0]
    path = folder / spec["file"]
    screen.readonly(path)
    require(
        sha(path) == spec["sha256"]
        and pq.read_schema(path).names == ["date", "instrument_id", "value"],
        "Invalid factor hash or columns",
    )
    frame = pd.read_parquet(path).rename(columns={"date": "trade_date"})
    require(
        not frame.duplicated(n.KEYS).any()
        and not frame[n.KEYS].isna().any().any()
        and len(frame) == spec["rows"]
        and frame.value.count() == spec["valid"]
        and frame.trade_date.min() == pd.Timestamp("2018-01-02")
        and frame.trade_date.max() == CUT
        and frame.trade_date.dt.normalize().equals(frame.trade_date)
        and pd.api.types.is_float_dtype(frame.value)
        and not np.isinf(frame.value).any(),
        "Invalid factor coverage",
    )
    return frame.set_index(n.KEYS).value.rename(EXT).sort_index(), {
        "id": name,
        "manifest_sha256": trusted,
        "sha256": spec["sha256"],
        "rows": spec["rows"],
        "valid": spec["valid"],
        "first": info["first"],
        "last": info["last"],
    }


def panel(folder):
    from . import hhi

    def minute(kind, expected):
        src = OLD / f"features_{kind}.parquet"
        require(sha(src) == expected, "Minute snapshot changed")
        frame = pd.read_parquet(src, columns=[*n.SIG, OPEN]).rename(
            columns={"signal_date": "trade_date"}
        )
        return (
            frame[frame.trade_date >= screen.START].set_index(n.KEYS).sort_index().astype(float)
        )

    prev = n.read(REPO / "result/round44/frozen_manifest.json")
    base = minute("full", RAW_SHA)
    pd.testing.assert_frame_equal(
        base.loc[:PREFIX],
        minute("dev", prev["inputs"]["features_dev.parquet"]),
        check_exact=True,
    )
    ex, details = external(folder)
    hh, meta = hhi.load()
    raw = base.join(ex, validate="one_to_one").join(hh, validate="one_to_one").astype(float)
    require(
        list(raw) == FEATURES
        and raw.index.is_unique
        and raw.index.get_level_values(0).max() <= CUT
        and not np.isinf(raw.to_numpy()).any()
        and raw.loc["2018":, HHI].count() > 0,
        "Wrong joined panel",
    )
    require(
        raw.index.isin(hh.index).all() and raw.loc["2018":].index.isin(ex.index).all(),
        "Unmatched input keys",
    )
    return raw, {
        "opening_sha256": RAW_SHA,
        "external": details,
        "hhi": meta,
        "joined_sha256": n.frame_digest(raw.reset_index()),
        "rows": len(raw),
    }


def freeze(folder):
    WORK.mkdir(exist_ok=True, parents=True)
    raw, sources = panel(folder)
    reg = registry()
    seal(REG, reg.to_csv(index=False).encode())
    plan = {
        "parent": "40cf5d80d1ab56fad6864a2b6adfe51535c797a0",
        "reference": "R7_FS01122_DUAL90_10_CLEAN",
        "fee": "ROUND7_FLAT_5BP",
        "stress": n.FEES,
        "AUTO_PROMOTE": False,
        "PRODUCTION_CONFIG_CHANGED": False,
        "LLM_CALLS": 0,
        "initial_cash": 300000,
        "stages": n.STAGES,
        "continuous_slices": {"dev": [2018, 2023], "holdout": [2024, 2025]},
        "preobserved": "All intervals previously inspected. Comparisons are retrospective.",
        "sources": sources,
        "data_version": n._check_sources(),
        "registry_sha256": sha(REG),
        "paths": len(reg),
        "accounts": len(list(tasks())),
        "candidates": NAMES,
        "hf": {
            "columns": [OPEN, EXT],
            "ten_five_hf": HF,
            "model": "Ten original 3 mature calendar years and forecast keys, label_exit_rule_net, XGBRanker rank:ndcg depth 2, 100 trees, five percentile seeds. Missing external before 2018 stays missing.",
            "seeds": list(n.SEEDS),
        },
        "residual": {
            "base": "Retain both original scores. Fit Five and Ten separately. Mature 3 prior calendar years. Center cross-sectional percentiles. Same eligible universe as R44.",
            PAIR: {
                "weights": {OPEN: 0.5, HHI: 0.5},
                "method": "Two independent R44 screen.fold fits. Combine unscaled predictions before normalization.",
            },
            RIDGE: {
                "alpha": 100.0,
                "columns": FEATURES,
                "method": "OLS project features and target on original training inputs per head, then joint L2 with no intercept. Missing feature contributions zero at inference.",
            },
            "common": "Per head apply R44 overlay once after combination, daily sample sd 0.02 before clip +/-0.06, zero for negligible dispersion. Original ranking, 90/10, native risk and execution.",
        },
        "controls": {
            "seeds": SEEDS,
            "shuffle": "HF daily eligible scores before blending, paired across weights. For residuals, permute raw vectors together within date and missingness pattern, including training, refit both heads. Same seed schedule for all.",
            "fixed": "Hold R7 daily multiplier for every candidate and shuffle. S0 both phases.",
            "ALLNAN": "Blank all candidate inputs. Require exact baseline scores, risk and daily books.",
            "FUTURE": "Transform all candidate columns after 2023-12-29 to -1.73*x+0.91, refit, require identical prefixes.",
        },
        "schedule": "R7 and four candidates all S0-S3 and eight S0 cash resets. Every other path both stages S0.",
        "inference": {
            "family": 204,
            "holm_size": 408,
            "padded_trials": 506,
            "growth": "Joint one-sided paired log growth HAC(20) Holm for two stages. Separate Holm for Sharpe bootstrap. Absolute DSR. Add 302 prior trials as sensitivity.",
            "bootstrap": "20-session paired circular blocks, 5000 draws, seed 44017, 95% equal tailed intervals",
            "randomization": "Strictly lower share, worst tied Sharpe rank, upper add-one p. Separate Holm per risk over 4 candidates x 2 phases.",
            "decision": "Apply R45 gates. Higher Sharpe and CAGR, growth Holm p<0.05 and DSR>=0.95, no Sharpe loss at S1-S3, both native and fixed Sharpe above null median in both phases, positive extension and >=5/8 reset wins. Controls ineligible. No automatic promotion.",
        },
    }
    seal(
        LOCK,
        (
            json.dumps(plan, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
            + "\n"
        ).encode(),
    )
    print(
        "Frozen",
        sha(LOCK),
        plan["accounts"],
        "native books",
        len(raw),
        "factor rows",
        flush=True,
    )
    return raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-factor-dir", required=True, type=Path)
    freeze(parser.parse_args().external_factor_dir)
