"""Revalidate inherited data and preregister the complete eleven-slot matrix."""
from datetime import datetime, timezone
import subprocess

import pandas as pd
from first_board_hermes import baseline as ranker, fixed_sleeve_backtest as engine

from core.round27.io import copy_file, write_json
from core.round30_r7_v1.baseline import KEYS, read, verify_hash
from core.stock_readonly import sha256_file

from .contract import (ALPHA, AUCTION_THRESHOLD, BASE, BASELINE_STRATEGY_ID, BOOT, COSTS, E0, FEATURES, FORMAL,
                       FROZEN_GATES, MATRIX, NEAR, NO_RISK, PRIOR_E0, REPO, RULES, S0, SEEDS, STAGES, STYLE_THRESHOLD, digest)

PRIOR="round30_r7_v1"


def novelty(project,root):
    cols=["new_factor","nearest_old_factor","old_formula","new_formula","same_or_different","prior_status",
          "prior_comparator","prior_result_path","decision"]
    entries=[
      [FEATURES["P1"],"r21_m3_earnings_info_age","Distance in market sessions from last known revenue-growth metric",
       RULES["P1"],"Different: arrival clock versus standardized unexpected parent earnings","ACTUAL_NOT_SUPPORTED",
       "v5","result/round21_2","CONTINUE"],
      [FEATURES["P1"],"r21_m1_rev_yoy_change / r21_m2_ocf_over_abs_np / r21_m4_growth_quality_div",
       "Difference of revenue YoY; OCF divided by abs net profit; revenue YoY less parent net-profit YoY",
       RULES["P1"],"Different: no own prior seasonal profit surprises or volatility normalization","ACTUAL_NOT_SUPPORTED",
       "v5","result/round21_2","CONTINUE"],
      [FEATURES["P2"],"g1_ret_5 / r21_j4_prior_ret_per_turnover / r22_a3_ret20_mkt_beta_resid",
       "5-day price momentum; prior return per turnover; ret20 minus trailing beta times market return",
       RULES["P2"],"Different: direction frequency × absolute return, no market beta or turnover","LEGACY_ACTIVE / ACTUAL_NOT_SUPPORTED / DIAGNOSTIC",
       "R7 / v5 / v5","research/factor_zoo/registry.csv","CONTINUE_WITH_RET60"],
      [FEATURES["P2"],"r29_pre_salience10 / r29_lmsw_c2_252","Salience-weighted prior return; fixed-window lottery-tail return skew",
       RULES["P2"],"Different: unsigned frequency imbalance with cumulative return direction; no salience weights or tail sorting",
       "ACTUAL_NOT_SUPPORTED","R7","result/round30_r7_v1/factor_decisions.csv","CONTINUE_WITH_RET60"],
      [FEATURES["P3"],"volume_leads_amplitude_corr, dvp/dvn/dpn",
       "Hermes V_AR_CORR is one-sided amplitude; vendor DVP/DVN/DPN signed component correlations, unavailable raw formula; observed ranges exceed [-1,1]",
       RULES["P3"],"No same formula evidenced; signed adjacent both directions and verified pre-touch restriction absent",
       "PIT_UNCERTAIN / CATALOG_ONLY","none","baseline_v5_audit/data_catalog/field_catalog_v5_relevant.csv","CONTINUE"],
      [FEATURES["P3"],"g_prim_px_vol_corr / r21_k4_signed_path_vol_pressure",
       "Contemporaneous pre-touch price/amount correlation; whole-day signed-volume path statistic",
       RULES["P3"],"Different: two time directions, signed log returns, same paired minute triples",
       "LEGACY_ACTIVE / ACTUAL_NOT_SUPPORTED","R7 / v5","result/round21_2","CONTINUE"],
      [FEATURES["P3"],"pre-limit time/first-touch speed/reseal/entropy",
       "Event clock, seal or reopening paths and distribution of minute volume",
       RULES["P3"],"Different: signed lag asymmetry rather than event duration or entropy","LEGACY_ACTIVE / ACTUAL_NOT_SUPPORTED / DATA_INSUFFICIENT",
       "R7 / v5","research/factor_zoo/registry.csv","CONTINUE"],
      ["excluded","r17_a_stock_prior_success / r21_j3_preboard_high_prox / r22_b1_dyn_peer_ret_d1",
       "Mature-label stock EB; price distance to historical high; historical-correlation peer D-1 mean",
       "Excluded by Round31 contract","Excluded families","ACTUAL_NOT_SUPPORTED / DIAGNOSTIC","v5",
       "result/round17; result/round21_2; research/factor_zoo/registry.csv","EXCLUDED"]]
    from core.round28.contract import RULES as F
    from core.round30.contract import FORMULAS as N
    old={"pre_event_cto20":"F1","t1_profit_supply":"F2","overhead_cost_mass":"F3"}
    old_desc={"r29_lmsw_c2_252":"252-session size-adjusted C2 lottery skew","r29_apl_beta60":"60-session limit-breadth beta",
              "r29_pre_salience10":"10-session salient return","r29_pre_turnover_cv20":"20-session turnover CV"}
    d=pd.read_csv(REPO/"result/round30_r7_v1/factor_decisions.csv")
    for f in [*old,*old_desc,*list(N)[:3]]:
        status="ACTUAL_R7_" + "/".join(d.loc[d["factor"].eq(
             old.get(f,{"r29_lmsw_c2_252":"G1","r29_apl_beta60":"G2","r29_pre_salience10":"G3","r29_pre_turnover_cv20":"G4",
                        "r30_chl20":"N1","r30_leader_oc_d":"N2","r30_rskew_d":"N3"}.get(f))),"status"].unique())
        formula=F[old[f]]["formula"] if f in old else old_desc.get(f,str(N.get(f)))
        entries.append(["excluded",f,formula,"Excluded by Round31 contract","Prior frozen family",status,
            "R7 main; earlier exploratory v5/fs00263 kept separate","result/round30_r7_v1/factor_decisions.csv","EXCLUDED"])
    out=root/"audit/novelty_audit.csv"
    pd.DataFrame(entries,columns=cols).to_csv(out,index=False)
    groups=["core/round7","core/round17","core/round18"]
    groups.extend(f"core/{d.name}" for d in sorted((project/"core").iterdir()) if d.is_dir() and
                  d.name.split("_")[0] in ("round21","round22"))
    docs=["research/factor_zoo/registry.csv","research/factor_zoo/registry.yaml",
          "result/round30_r7_v1/factor_decisions.csv","result/round28/ROUND28_REPORT.md","result/round29/ROUND29_REPORT.md",
          "result/round30/ROUND30_REPORT.md"]
    files={g:sha256_file(REPO/g) for g in docs}
    for g in groups:
        d=project/g
        files[g]=digest([(p.name,sha256_file(p)) for p in sorted(d.glob("*.py"))])
    old=project.parent.parent/"tools/research_first_board_hermes_candidate_factors.py"
    files["stock_hermes_screen"]=sha256_file(old)
    files["original_full44_manifest"]=sha256_file(HEADS_FIVE_MANIFEST())
    write_json(root/"audit/novelty_sources.json",{"sha256":files,"audit_sha256":sha256_file(out)})
    return sha256_file(out)


def HEADS_FIVE_MANIFEST():
    from core.round7.contract import FIVE_HEAD
    return FIVE_HEAD.panel_dir/"manifest.json"


def prepare(project,root):
    prior=project/"result"/PRIOR
    tracked=REPO/"result"/PRIOR
    docs=["baseline_identity.json","audit/original_window_parity.json","audit/data_sources.json","audit/start.json",
          "audit/training.json","audit/execution_chains.json","audit/accounts.json"]
    for name in docs:
        verify_hash(prior/name,sha256_file(tracked/name))
    ident=read(prior/"baseline_identity.json")
    start=read(prior/"audit/start.json")
    from pathlib import Path
    verify_hash(Path(engine.__file__),start["engine_sha256"])
    verify_hash(Path(ranker.__file__),start["ranker_sha256"])
    for path, expected in ident["bound_source_hashes"].items():
        verify_hash(project/path,expected)
    if ident["baseline_strategy_id"]!=BASELINE_STRATEGY_ID:
        raise AssertionError("Prior registered baseline was not native R7")
    for src in ("core/local_executor.py","core/round7/contract.py","core/round7/risk.py","core/round7/blend.py",
                "src/first_board_hermes/fixed_sleeve_backtest.py","src/first_board_hermes/baseline.py"):
        import hashlib
        content=subprocess.check_output(["git","-C",str(REPO),"show",f"{BASE}:{src}"])
        verify_hash(REPO/src,hashlib.sha256(content).hexdigest())
    orig=read(prior/"audit/data_sources.json")
    for name,h in orig["materialized"].items():
        verify_hash(prior/name,h)
        if name.startswith("data/"):
            link=root/name
            if not link.exists():
                link.symlink_to(prior/name)
            verify_hash(link,h)
    chains=read(prior/"audit/execution_chains.json")["matrix"][PRIOR_E0]
    fit=read(prior/"audit/training.json")
    for h in ("five","ten"):
        name=f"{h}_base.parquet"
        file=prior/"private/scopes"/name
        verify_hash(file,fit["scopes"][name])
        link=root/"private/scopes"/name
        link.parent.mkdir(parents=True,exist_ok=True)
        if not link.exists():
            link.symlink_to(file)
        verify_hash(link,fit["scopes"][name])
    identity={**ident,"baseline_experiment_id":E0,"prior_experiment_id":PRIOR_E0,"verified_parent":BASE,
              "engine_sha256":start["engine_sha256"],"ranker_sha256":start["ranker_sha256"],"reuse_of_archive_parity":True}
    write_json(root/"baseline_identity.json",identity)
    copy_file(root/"audit/original_window_parity.json",prior/"audit/original_window_parity.json")
    novelty_hash=novelty(project,root)
    prereg={"baseline_strategy_id":BASELINE_STRATEGY_ID,"baseline_experiment_id":E0,"parent":BASE,
            "matrix":MATRIX,"diagnostic_only":NO_RISK,"diagnostic_execution":[S0],"definitions":RULES,
            "economic_family":list(FORMAL),"economic_gate":FROZEN_GATES,"hypothesis_direction":"positive",
            "blocked_slots":"put untested slots in Holm as p=1; SPA reference slots use the identical E0 loss, with no candidate result claimed",
            "statistical_controls":{"P2":"intersection-union max(p versus E0, p versus matched RET60) before Holm",
                                    "significance":ALPHA,"tests":"paired circular returns and Hansen SPA on formal slots","adoption":"both phase economics, six-slot Holm and SPA <=.05, lower paired daily return CI>0 vs E0 and matched RET60 for P2"},
            "statistics":BOOT,"score05":"0.05*((average rank-.5)/n-.5); neutral missing, n<5, all tied; never rerank original fusion",
            "five":"original features, target, fit mask and contract; optional add native NaN; verified original Ten",
            "seeds":SEEDS,"risk_thresholds":[STYLE_THRESHOLD,AUCTION_THRESHOLD],"stages":STAGES,"fees":COSTS,
            "factors":FEATURES,"controls":NEAR,"source_lineage":"Inherited hash-verified R7 panels and market. FIP verified post-adjusted Hermes daily prices. Minute archives then named SDK recovery. Financial consolidated original disclosures vs confirmation actual dates plus PIT quarterly values. Physical source versions pinned per factor before its accounts.",
            "baseline_input_hash":orig["data_version"],"baseline_model_hashes":fit["scopes"],"novelty_sha256":novelty_hash}
    prereg["sha256"]=digest(prereg)
    file=root/"audit/preregistration.json"
    if file.exists() and read(file)["sha256"]!=prereg["sha256"]:
        raise AssertionError("Round31 preregistration would change")
    if not file.exists():
        write_json(file,prereg)
    copy_file(REPO/"configs/round31_r7_v1/preregistration.json",file)
    write_json(root/"audit/inherited_data.json",{"status":"VERIFIED","data_version":orig["data_version"],
               "materialized":{k:v for k,v in orig["materialized"].items() if k.startswith("data/")},
               "baseline_scopes":{k:v for k,v in fit["scopes"].items() if k in ("five_base.parquet","ten_base.parquet")},
               "prior_baseline_chain":chains,"recorded_utc":datetime.now(timezone.utc).isoformat()})
    return identity


def keys(root):
    f=pd.concat([pd.read_parquet(root/"data"/f"{head}_{kind}.parquet",columns=KEYS)
                 for head in ("five","ten") for kind in ("train","candidates")],ignore_index=True)
    return f.drop_duplicates().query("trade_date >= '2015-01-01'").sort_values(KEYS).reset_index(drop=True)
