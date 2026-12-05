"""Verify the pinned parent and freeze the Round32 experiment before accounts."""
from datetime import datetime, timezone
import subprocess

import pandas as pd
import yaml
from first_board_hermes import baseline as ranker, fixed_sleeve_backtest as engine
from pathlib import Path

from core.round27.io import copy_file, write_json
from core.round28.data import sources
from core.round30_r7_v1.baseline import read,verify_hash
from core.stock_readonly import sha256_file

from .contract import (ALPHA,AUCTION_THRESHOLD,BASE,BASELINE_STRATEGY_ID,BOOT,COSTS,E0,FIELDS,FROZEN_GATES,
    MATRIX,PRIOR_E0,REPO,RULES,SEEDS,STAGES,STATES,STYLE_THRESHOLD,digest)


def novelty(root):
    paths = ["research/factor_zoo/registry.csv","core/round17/factors.py","core/round18/contract.py",
             "core/round21_4/contract.py","core/round22/contract.py","core/round22_3/contract.py",
             "result/round30_r7_v1/ROUND30_R7_V1_REPORT.md","configs/round30_r7_v1/preregistration.json",
             "result/round31_r7_v1/ROUND31_R7_V1_REPORT.md","result/round31_r7_v1/audit/novelty_audit.csv",
             "configs/round31_r7_v1/preregistration.json"]
    hashes = {p:sha256_file(REPO/p) for p in paths if (REPO/p).is_file()}
    archive = subprocess.check_output(["git","-C",str(REPO),"show",
        "767119e0a158573054eb7035730f0301cdde8cec:result/round22_5/ROUND22_5_RESEARCH_REPORT.md"])
    import hashlib
    hashes["round22_5:ROUND22_5_RESEARCH_REPORT.md"] = hashlib.sha256(archive).hexdigest()
    g = pd.read_csv(REPO/paths[0])
    evidence = [
        ("P1","r22_a3_ret20_mkt_beta_resid","Stock ret20 minus own rolling market beta times market ret20",
         "Uses issuer bond D residual against own equity and other issuers' traded bonds","v5","EXPLORATORY_DIAGNOSTIC",paths[4]),
        ("P2","t1_profit_supply / overhead_cost_mass","Prior traded-share cost/profit distribution; no announcement-based future dates",
         "Potential newly eligible shares on a then-announced schedule; denominator genuine share ADV","R7","ACTUAL_NOT_SUPPORTED",paths[6]),
        ("P3","r29_apl_beta60 / r22_a3_ret20_mkt_beta_resid","60-session limit breadth loading; stock market-adjusted 20-day cumulative return",
         "Nested same-row OLS R2 ratio from four exchange-day market lags","R7 / v5","ACTUAL_NOT_SUPPORTED / EXPLORATORY_DIAGNOSTIC",paths[6]),
    ]
    rows = [[FIELDS[x],prior,formula,RULES[x],difference,comp,status,src,"CONTINUE_PIT_CHECK"]
            for x,prior,formula,difference,comp,status,src in evidence]
    for pattern in ("资金流","大单","净流","连续性"):
        hit = g.loc[g.astype(str).apply(lambda col: col.str.contains(pattern,regex=False)).any(axis=1)]
        for entry in hit.itertuples(index=False,name=None):
            record = [entry[0], entry[0], str(entry[3]),"Excluded","Prior flow family","v5",
                      "See actual Round21.4 implementation and Round22 series",paths[3],"EXCLUDED"]
            if record not in rows:
                rows.append(record)
    columns = ["factor_id","nearest_prior_factor","prior_formula","proposed_formula","information_difference",
               "prior_comparator","prior_status","evidence_path","decision"]
    out = root/"audit/novelty_audit.csv"
    pd.DataFrame(rows,columns=columns).to_csv(out,index=False)
    write_json(root/"audit/novelty_sources.json",{"sha256":hashes,"audit_sha256":sha256_file(out)})
    return sha256_file(out)


def prepare(project,root):
    prior = project/"result/round31_r7_v1"
    parent = REPO/"result/round31_r7_v1"
    ident = read(parent/"baseline_identity.json")
    alias = yaml.safe_load((REPO/"configs/baselines/aliases.yaml").read_text())
    assert ident["baseline_strategy_id"] == alias["current_research"]["baseline_v1"] == BASELINE_STRATEGY_ID
    for m,k in ((engine,"engine_sha256"),(ranker,"ranker_sha256")):
        verify_hash(Path(m.__file__),ident[k])
    for name in ("baseline_identity.json","ROUND31_R7_V1_REPORT.md","audit/inherited_data.json",
                 "audit/execution_chains.json","audit/model_reuse_and_training.json"):
        verify_hash(prior/name,sha256_file(parent/name))
    inherited = read(prior/"audit/inherited_data.json")
    for name,h in {**inherited["materialized"],**{"private/scopes/"+k:v for k,v in inherited["baseline_scopes"].items()}}.items():
        verify_hash(prior/name,h)
        if not (root/name).is_file():
            (root/name).symlink_to((prior/name).resolve(strict=True))
        verify_hash(root/name,h)
    write_json(root/"audit/inherited_data.json",inherited)
    root_id = {**ident,"baseline_experiment_id":E0,"prior_experiment_id":PRIOR_E0,"verified_parent":BASE}
    write_json(root/"baseline_identity.json",root_id)
    policy = REPO/"configs/round32_r7_v1/availability_policy.md"
    marker = root/"audit/availability_freeze.json"
    if not marker.is_file():
        write_json(marker,{"frozen_utc":datetime.now(timezone.utc).isoformat(),"sha256":sha256_file(policy),
                    "basis":"frozen source-field rules prior to candidate account outcome"})
    else:
        verify_hash(policy,read(marker)["sha256"])
    old,new,_ = sources(project)
    copy_file(root/"audit/original_window_parity.json",parent/"audit/original_window_parity.json")
    prep = {
        "parent":BASE,"baseline":BASELINE_STRATEGY_ID,"baseline_experiment":E0,"matrix":MATRIX,
        "factors":FIELDS,"states":STATES,"definitions":RULES,"seeds":SEEDS,"risk_thresholds":[STYLE_THRESHOLD,AUCTION_THRESHOLD],
        "stages":STAGES,"fees":COSTS,"statistics":BOOT,"economic":FROZEN_GATES,"alpha":ALPHA,
        "statistics_controls":"max(one-sided p vs E0, one-sided p vs own state model) prior to Holm over three slots; unavailable slots p=1. SPA only actually observed formal NAV series. Promotion also requires positive value vs state portfolio in both stages, multiple-test evidence and positive 95% paired return lower bound against both references.",
        "intervention":"At least 1 completed or still-open actual fill-identity change in the phase; <5 differing fill identity days in either phase triggers INSUFFICIENT_EVIDENCE.",
        "new_factor_deadline":"D+1 09:15 Asia/Shanghai", "predictions":"Original masks, Ten adds state fields and conditional numeric value native NaN; Five unchanged",
        "snapshots":[old.metadata.fingerprint,new.metadata.fingerprint], "baseline_data":inherited["data_version"],
        "scope_hashes":inherited["baseline_scopes"], "novelty":novelty(root), "auto_promote":False,
        "design_source_hashes":{name:sha256_file(REPO/"core/round32_r7_v1"/name) for name in ("contract.py",)},
    }
    fn = root/"audit/preregistration.json"
    if not fn.exists():
        prep["frozen_utc"] = datetime.now(timezone.utc).isoformat()
        prep["sha256"] = digest(prep)
        write_json(fn,prep)
    else:
        prev = read(fn)
        prep["frozen_utc"] = prev["frozen_utc"]
        assert digest(prep) == prev["sha256"], "Frozen preregistration changed"
    copy_file(REPO/"configs/round32_r7_v1/preregistration.json",fn)
    return root_id
