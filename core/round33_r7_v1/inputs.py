"""Pin source and model identities and freeze all alternatives before reading P&L."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import subprocess

import pandas as pd
import yaml
from first_board_hermes import baseline as native_ranker, fixed_sleeve_backtest as native_engine

from core.round27.io import copy_file,write_json
from core.round30_r7_v1.baseline import read,verify_hash
from core.stock_readonly import sha256_file

from .contract import (ALPHA,AUCTION_THRESHOLD,BASE,BASELINE_STRATEGY_ID,BOOT,BRANCH,COSTS,DIAGS,E0,FEATURES,
                       FORMAL,FROZEN_GATES,MAIN_REFS,MATRIX,PRIOR_E0,REPO,ROUND32_REFERENCE,RULES,SEEDS,STAGES,STYLE_THRESHOLD,digest)


def archive_bytes(sha,name):
    return subprocess.check_output(["git","-C",str(REPO),"show",f"{sha}:{name}"])


def verified_archive(project,round_name,name,sha):
    path = project/"result"/round_name/name
    raw = archive_bytes(sha,f"result/{round_name}/{name}")
    verify_hash(path,hashlib.sha256(raw).hexdigest())
    return path


def novelty(root):
    paths = ["research/factor_zoo/registry.csv","research/factor_zoo/registry.yaml",
        "baseline_v5_audit/data_catalog/data_catalog_server_full.csv","core/round17/factors.py","core/round18/contract.py",
        "core/round21_4/contract.py","core/round22/contract.py","core/round22_3/contract.py","core/round29/factors.py",
        "core/round27/features.py","configs/round31_r7_v1/preregistration.json","result/round31_r7_v1/audit/novelty_audit.csv",
        "result/round30_r7_v1/factor_decisions.csv","result/round31_r7_v1/factor_decisions.csv"]
    frozen = {p:sha256_file(REPO/p) for p in paths if (REPO/p).is_file()}
    prior = archive_bytes(ROUND32_REFERENCE,"result/round32_r7_v1/ROUND32_R7_V1_REPORT.md")
    frozen["round32_r7_v1:ROUND32_R7_V1_REPORT.md"] = hashlib.sha256(prior).hexdigest()
    rows = [
        (FEATURES["Q1"],"Round31 SUE / r21_m3_earnings_info_age / RET20",RULES["Q1"],
         "Formal report date then two realized market-adjusted days; SUE uses earnings innovation, age uses time, RET20 has no event clock",
         "NEW_MECHANISM","R7 and v5 historical comparisons"),
        (FEATURES["Q2"],"r32_announced_unlock_adv5 / historical float growth",RULES["Q2"],
         "Same announced-supply hypothesis as Round32, distinct normalization, fixed sign and Five/score access. Round32 was PIT-blocked, no credible account or failed result under either formula",
         "RELATED_UNTESTED_FORMULA","Round32 PIT audit / corrected Round30"),
        ("correction","r29_lmsw_c2_252","OLS D-252..D-1, r_t on intercept, lagged r and lagged r times turnover innovation",
         "Uses the coefficient of the interaction term. Source is Llorente-style regression.",
         "AUDIT_CORRECTION","core/round29/factors.py::pre_event"),
        ("correction","g_prim_px_vol_corr","Pearson contemporaneous log minute-close differences vs same-minute traded amount over the full D session",
         "Full session from source input, first diff is absent, constant-return special case 0",
         "AUDIT_CORRECTION","core/round27/features.py::_px_amount_corr"),
    ]
    path = root/"audit/novelty_audit.csv"
    pd.DataFrame(rows,columns=["factor","prior","definition","comparison","decision","evidence"]).to_csv(path,index=False)
    write_json(root/"audit/novelty_sources.json",frozen)
    return sha256_file(path)


def prepare(project,root):
    prior = project/"result/round31_r7_v1"
    for name in ("baseline_identity.json","audit/inherited_data.json","audit/execution_chains.json",
                 "audit/model_reuse_and_training.json","ROUND31_R7_V1_REPORT.md"):
        verified_archive(project,"round31_r7_v1",name,BASE)
    ident = read(prior/"baseline_identity.json")
    aliases = yaml.safe_load((REPO/"configs/baselines/aliases.yaml").read_text())["current_research"]
    if ident["baseline_strategy_id"]!=BASELINE_STRATEGY_ID or aliases["baseline_v1"]!=BASELINE_STRATEGY_ID:
        raise AssertionError("Wrong baseline identity")
    for module,key in ((native_engine,"engine_sha256"),(native_ranker,"ranker_sha256")):
        verify_hash(Path(module.__file__),ident[key])
    inherited = read(prior/"audit/inherited_data.json")
    fields = {**inherited["materialized"],**{f"private/scopes/{n}":h for n,h in inherited["baseline_scopes"].items()}}
    for name,h in fields.items():
        verify_hash(prior/name,h)
        if not (root/name).is_file():
            (root/name).symlink_to((prior/name).resolve())
        verify_hash(root/name,h)
    prior_market = verified_archive(project,"round32_r7_v1","audit/factor_P3.json",ROUND32_REFERENCE)
    h = read(prior_market)["market_input_sha256"]
    market = project/"result/round32_r7_v1/data/market_delay_inputs.parquet"
    verify_hash(market,h)
    archive_doc = verified_archive(project,"round31_r7_v1","audit/data_manifest.json",BASE)
    inherited["market_ex_self_reference"] = {"source":"Round32 historical A-share aggregate","sha256":h,"stages":STAGES}
    write_json(root/"audit/inherited_data.json",inherited)
    write_json(root/"baseline_identity.json",{**ident,"baseline_experiment_id":E0,"parent":BASE,
              "prior_experiment_id":PRIOR_E0,"baseline_data_hash":inherited["data_version"]})
    fresh = {
        "round":33,"branch":BRANCH,"experiment_id_namespace":"R32 as frozen by user","parent":BASE,"baseline":BASELINE_STRATEGY_ID,
        "baseline_experiment":E0,"engine_sha256":ident["engine_sha256"],"ranker_sha256":ident["ranker_sha256"],
        "heads":ident["heads"],"model_parameters":ident["model_parameters"],"seeds":SEEDS,"risk":[STYLE_THRESHOLD,AUCTION_THRESHOLD,.45],
        "native_wrapper":sha256_file(REPO/"core/round30_r7_v1/accounts.py"),
        "baseline_data":inherited["data_version"],"model_scopes":inherited["baseline_scopes"],"market_aggregate_sha256":h,
        "inherited_financial_manifest_sha256":sha256_file(archive_doc),
        "formulas":RULES,"columns":FEATURES,"market_selection":"verified historical A-shares excluding self; no current constituent backfill",
        "thresholds":FROZEN_GATES,"actual_trade_gate":"top1 or top2 actual fill stock/rank identity change; plan-only, shares-only or multiplier-only excluded",
        "fixed_score":"R31 score05; same gap pool, average percentile; floor 5, tied and NaN neutral",
        "stats":BOOT,"alpha":ALPHA,"Holm_family":list(FORMAL),"blocked_p":1,
        "SPA_family":"actual new economic variants alone; every alternative compared with matched phase E0",
        "promotion":"Both phase economic gates and Holm + SPA + positive paired lower bound, prospective validation only",
        "blocked_source_policy":"Unknown PIT, settlement cash flow, market and disclosure stay missing. Q2 with failed source audit has no account",
        "matrix":MATRIX,"archive_refs":MAIN_REFS,"diagnostics":DIAGS,"stages":STAGES,"fees":COSTS,
        "novelty_sha256":novelty(root),"stage2":"previously reviewed extension",
        "engine_assumption":"same daily open supplies R7 opening context and simulated buy reference; original execution limits and book marking",
        "AUTO_PROMOTE":False,"CURRENT_CHANGED":False,
    }
    path = root/"audit/preregistration.json"
    if path.exists():
        fresh["frozen_utc"] = read(path)["frozen_utc"]
        assert digest(fresh)==read(path)["sha256"],"Preregistration changed"
    else:
        fresh["frozen_utc"] = datetime.now(timezone.utc).isoformat()
        fresh["sha256"] = digest(fresh)
        write_json(path,fresh)
    copy_file(REPO/"configs/round33_r7_v1/preregistration.json",path)
