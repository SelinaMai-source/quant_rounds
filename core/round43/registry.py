"""Register the nine fixed designs before calculating account returns."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from core.round40.contract import (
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
from core.round42.external import inspect
from core.round42.registry import control_dir

from .capture import PRIVATE

OUT = PRIVATE.parent
SPEC = OUT / "frozen_manifest.json"
REGISTER = OUT / "multiple_testing_registry.csv"
REF = "R7_REF"
A1 = "R43_A1_AUC_RANK2_GATE"
A2 = "R43_A2_AUC_DUAL_SIZING"
B1 = "R43_B1_LONG_DROP5"
B2 = "R43_B2_HEDGED_DROP5"
CODES = [REF, A1, A2, B1, B2, "R43_C_80_20", "R43_C_70_30", "CASH_80_20", "CASH_70_30"]
SCENES = (*SCENARIOS, "ALLNAN", "SHUFFLE", "FUTURE")
INDEX = "000905.SH"
ARCH = ROOT.parent / "round41_r7_v1_rank2_forensics/result/round41/private"
PREVIOUS = read(ROOT / "result/round42/frozen_manifest.json")
PARENT = "886d02489d12e301c325529c52c26dc481a94396"


def trials():
    result = ["code,role,counted,dsr_trials"]
    for i, code in enumerate(CODES):
        role = [
            "baseline",
            "auction",
            "auction",
            "long",
            "hedged",
            "mix",
            "mix",
            "cash",
            "cash",
        ][i]
        result.append(f"{code},{role},1,9")
    for mode in SCENES[1:]:
        result.append(f"{mode},prespecified_control,0,9")
    return "\n".join(result) + "\n"


def inputs():
    require(sources() == PREVIOUS["sha256"], "R7 changed")
    control = digest(control_dir("P2_HALF") / "orders.parquet")
    require(control == PREVIOUS["controls"]["P2_HALF"]["orders"], "Prior hits changed")
    cache = read(ARCH / "market.json")
    require(
        digest(ARCH / "market.parquet") == cache["sha256"]
        and cache["snapshot"] == PREVIOUS["snapshot"]["snapshot_fingerprint"],
        "Market cache changed",
    )
    return {
        "prior_orders": control,
        "dev_market": cache,
        "cutoff_engine": digest(ROOT / "src/first_board_hermes/fixed_sleeve_backtest.py"),
        "reference_lock": digest(ROOT / "result/round42/frozen_manifest.json"),
        "external_manifest": PREVIOUS["external"]["manifest_sha256"],
        "index": {
            part: digest(PRIVATE / "index" / f"{INDEX}_{part}.parquet")
            for part in ("dev", "holdout")
        },
    }


def register(directory, archive):
    require(
        not SPEC.exists()
        and not REGISTER.exists()
        and not (PRIVATE / "dev").exists()
        and not (OUT / "auction_gate.json").exists(),
        "Late registration",
    )
    require(inspect(directory) == PREVIOUS["external"], "Changed sealed batch")
    info = {
        "registered_utc": datetime.now(UTC).isoformat(),
        "parent": PARENT,
        "baseline": "R7_FS01122_DUAL90_10_CLEAN",
        "alias": "baseline_v1",
        "reference": verify_archive(),
        "fees": "ROUND7_FLAT_5BP",
        "periods": PERIODS,
        "historically_observed_holdout": True,
        "AUTO_PROMOTE": False,
        "PRODUCTION_CONFIG_CHANGED": False,
        "retrain": False,
        "external_calls_to_language_models": 0,
        "subset_search": False,
        "codes": CODES,
        "scenario_order": SCENES,
        "trials": 9,
        "inputs": inputs(),
        "auction_archive": {
            name: digest(archive / name)
            for name in ("local_checksums.json", "auction_features.parquet", "keys.parquet")
        },
        "registry_sha256": sha256(trials().encode()).hexdigest(),
        "timing": "Partition by next opening date. No decision feature after 09:25:00 or without independent proof before execution. Official prints including exactly 09:25:00 cannot qualify. Missing means R7 size. No backfilling. Compute three features on development only. Holdout capture is an availability audit only unless promoted.",
        "forensics": "All original rank 2 exits and 187 verified prior hits. Sort net return with day/id ties, floor(n/5) per tail before dropping missing. Each family has six two-sided Mann-Whitney tests with Holm correction. Separate ex-post table has no decision authority.",
        "ranking": "P is the empirical mid CDF over the previous 252 development orders of the same rank, at least 60 finite, no current day. H(p)=clip((p-.75)/.25,0,1). Original scores and slots unchanged. No replacement.",
        A1: "Rank 2 only. Scale by 1 - .5 H(P(turnover)) max[H(1-P(efficiency)), H(P(amount ratio)) I(gap<=0), H(1-P(price change)) I(change<0)]. No reduction if incomplete.",
        A2: "Enable only if all-second decision efficiency Holm p<.05, higher winner median and strictly increasing mean net returns across all five efficiency quintiles. Scale each rank by 1-.5 I(gap<0) clip((.1-P(efficiency))/.1,0,1).",
        "A_gate": "Win >=4 of 6 calendar years versus R7 and negative mean original net return among reduced fills. No cuts cannot pass.",
        B1: "All 13 delivered positive-direction columns. Every 10 sessions from first close, on eligible listed >=1y non-ST non-paused non-pinned complete stocks, equal percentile ranks, ties by identifier. Top 50 initial. Drop up to five ineligible or worst beyond 80. Pending sells count toward 5. Keep survivors at unchanged units. Buy vacancies from unheld Top 50 on next open, 1/50 capital each limited by cash. No substitutions. 10bp each side. Annualized stock turnover 252 times mean daily half-sum notionals over prior NAV.",
        B2: "CSI 500 000905.SH close-to-close short on prior stock market-value weight. Net capital linked daily. Annual 4% negative carry /252 and 2bp of net hedge adjustment, including inception. Closing mark, no artificial liquidation. Simulated notional overlay.",
        "B_gate": "Development net Sharpe >=.80 and strictly positive net PnL. B1 fixed priority if both pass. Neither passes means C_BLOCKED, no mixes or holdout evaluation. Only accepted designs can be evaluated beyond development.",
        "C": "Monthly prior-close capital weights 80/20 and 70/30, 10bp on one-way transfers. Same-weight cash counterfactuals required. Improve Sharpe and CAGR over cash, and prior full economic gates versus matched R7.",
        "checks": "S1/S2 +10/20bp buy slippage. S3 reject opening upper limits. S4 half new buy gap >=7%, S5 no new buy gap >=9%. ALLNAN fallback R7 or cash. SHUFFLE joint same-day seed 43043. Perturb future after 2022-12-30 (dev) or 2024-12-31 (full). No tuning.",
        "stats": "Paired daily returns circular blocks 20, 5000 draws seed 43017. 252 annualizer and calendar CAGR 365.25. DSR includes nine plans even if blocked. Daily Sharpe dispersion across distinct available development S0 paths, floored at 1/sqrt(n-1), sample skew and Pearson kurtosis. Controls not independent models. Missing returns have no DSR.",
    }
    REGISTER.write_text(trials())
    save(SPEC, info)
    print(info["registered_utc"], digest(SPEC))


def verify():
    spec = read(SPEC)
    require(
        spec["inputs"] == inputs()
        and spec["parent"] == PARENT
        and spec["codes"] == CODES
        and spec["trials"] == len(CODES)
        and spec["registry_sha256"] == digest(REGISTER)
        and REGISTER.read_text() == trials()
        and not spec["AUTO_PROMOTE"]
        and not spec["PRODUCTION_CONFIG_CHANGED"],
        "Lock mismatch",
    )
    return spec


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--external-factor-dir", type=Path, required=True)
    p.add_argument("--auction-archive", type=Path, required=True)
    args = p.parse_args()
    register(args.external_factor_dir, args.auction_archive)
