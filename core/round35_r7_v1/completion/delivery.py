"""Project verified research artifacts into the two publication scopes."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import re
import shutil

import pandas as pd

from coalpha.state import file_hash, read, write
from core.round27.io import write_text
from core.round35_r7_v1.contract import E0, E1, HEADS, S0, STAGES
from . import audit, ledger_runs

PUBLIC_TEXT = re.compile(r"(?i)(\br7\b|r7_|round\s*3[0-9]|quant[_ -]?rounds|一进二|首板|/home/|/data[0-9]/|https?://|\bsk-[A-Za-z0-9]+)")
SUMMARIES = (
    "ablations_attribution_by_period.csv", "controls_attribution_by_period.csv",
    "conditional_rank_accounts.csv", "factor_strata.csv",
    "g2_controls.csv", "mechanism_cards.md", "raw_prescore_by_period.csv", "risk_accounts.csv",
    "risk_by_period.csv", "risk_focus_2026.csv", "risk_reuse.json",
)
def _safe_payload(data):
    if not isinstance(data, dict):
        return None
    schema = data.get("schema", data)
    if not isinstance(schema, dict):
        return None
    clean = {key: schema[key] for key in ("code","fields","mechanism","window") if key in schema}
    encoded=json.dumps(clean,ensure_ascii=False,sort_keys=True)
    if PUBLIC_TEXT.search(encoded):
        return {"withheld_sha256": sha256(encoded.encode()).hexdigest()}
    return clean


def framework_snapshot(root, framework):
    folder=framework/"factors/routing_campaign_v2"
    trials=root/"private/discovery/trials"
    received=root/"private/discovery/received"
    work=root/"private/discovery"
    progress=read(root/"campaign_progress.json")
    payloads=[]
    adjudicated=set()
    for path in sorted(trials.glob("*.json")):
        row=read(path)
        adjudicated.add(row["id"])
        result={k:row[k] for k in ("id","family","status","parents","layers","intended_operation","request",
                                   "ast_hash","code_sha256","dependency_sessions","duplicate_of") if k in row}
        result["definition"]=_safe_payload(row.get("definition"))
        why=row.get("reason")
        result["reason"]=why if why and not PUBLIC_TEXT.search(why) else None
        result["attempts"]=[{"attempt":x["attempt"],"proposal":_safe_payload(x["payload"]),
                              "reason":x.get("reason") if not PUBLIC_TEXT.search(x.get("reason","")) else "private diagnostic"}
                             for x in row["attempts"]]
        result["numeric_pit"]={k:v for k,v in {"missing_fraction":row.get("coverage"),
                                 "values_sha256":row.get("values_sha256")}.items() if v is not None}
        result["development"]=[{k:e[k] for k in ("year","training_dates","effective_dates","coverage",
                                "nonoverlap_blocks","status","pass") if k in e} for e in row.get("development",[])]
        payloads.append(result)
    for path in sorted(received.glob("*.json")):
        row=read(path)
        if row["id"] not in adjudicated:
            payloads.append({k:v for k,v in row.items() if k!="payload"} |
                            {"status":"GENERATED_PENDING_AUDIT","proposal":_safe_payload(row["payload"])})
    reviews=[]
    for path in sorted((work/"reviews").glob("*.json")):
        r=read(path)
        reviews.append({"request":r.get("request"),"status":r.get("status","REVIEWED"),
                        "reviews":[{"id":x.get("id"),"logic":x.get("logic"),
                                    "reason":x.get("reason") if isinstance(x.get("reason"),str)
                                      and not PUBLIC_TEXT.search(x["reason"]) else None}
                                   for x in r.get("reviews",[]) if isinstance(x,dict)]})
    identity=read(work/"input_identity.json")
    write(folder/"candidates.json", {"candidates":payloads,"reviews":reviews,"progress":progress})
    write(folder/"api_audit.json", read(root/"api_audit.json"))
    write(folder/"qualified.json", read(root/"qualified_registry.json"))
    write(folder/"development_contract.json", identity | {
        "target_definition":"20-entry-session mean of matured, signed net opportunity difference",
        "family_order":["flow_payoff","seal_payoff","input_stability"],
        "schedule":[["initial",18],["mutation",16],["crossover",16]],
        "hard_bounds":{"fields":2,"total_trading_sessions":120,"developer_checks":[2020,2021]},
        "confirmation_feedback_returned_to_generator":False,
    })
    counts=Counter(x["status"] for x in payloads)
    write_text(folder/"README.md",
        "# V2 日期级因子阶段档案\n\n"
        f"状态为 `{progress['status']}`。已收到 {progress['actual_proposals']} 条有源码的提案。"
        f"严格研究合格 {progress['research_qualified']}/50。已完成发现批数为 {progress['completed_discovery_batches']}。\n\n"
        f"数值与时点检查通过 {counts['NUMERIC_PIT_VALID']}，技术拒绝 {counts['REJECTED']}，"
        f"重复 {counts['DUPLICATE']}，待审 {counts['GENERATED_PENDING_AUDIT']}。"
        "失败和修复随同候选归档。研究采用状态以独立资格库为准。\n\n"
        "[候选源码与审查](candidates.json) · [调用审计](api_audit.json) · "
        "[开发输入和冻结协议](development_contract.json) · [研究资格库](qualified.json)\n")


def _book_index(root):
    rows=[]
    for path in sorted(root.glob("*/books/*/*/summary.json")):
        bookmeta=read(path)
        ledgers=bookmeta["books"]
        stage,_,fee,nonce,_=path.relative_to(root).parts
        trace=[ledgers[k]["sha256"] for k in ("orders.parquet","trades.parquet","cashflows.parquet","terminal.parquet")]
        rows.append({"stage":stage,"fee":fee,"code":nonce,"terminal_nav":bookmeta["terminal_nav"],
                     "reused_native":path.parent.is_symlink(),"summary_sha256":file_hash(path),
                     "trajectory_sha256":sha256("".join(trace).encode()).hexdigest(),
                     **{str(k).replace(".parquet","_sha256"):v["sha256"] for k,v in ledgers.items()}})
    _write_csv(root/"native_book_index.csv",pd.DataFrame(rows))


def _write_csv(path, frame):
    write_text(path,frame.to_csv(index=False))


def _frequency_and_actions(root):
    stats=pd.read_csv(root/"g2_controls.csv")
    actions=pd.read_csv(root/"control_logs_formal.csv",parse_dates=["entry_date"])
    set_columns={"five":HEADS[0].features, "ten":HEADS[1].features}
    e1cols=set_columns | {"five":tuple(x for x in set_columns["five"] if x!="h4_large_net_to_turnover")}
    names={E0:set_columns,E1:e1cols}
    rows=[]
    for flavor in ("legacy_pilot_decisions","control_logs_formal"):
        path=root/f"{flavor}.csv"
        log=pd.read_csv(path)
        if log.empty:
            continue
        for head in set_columns:
            for time_col,expert_col in (("before","previous_expert"),("after","expert_id")):
                sets=log[expert_col].map({k:"|".join(v[head]) for k,v in names.items()})
                log[f"{head}_{time_col}"]=sets
                log[f"{head}_{time_col}_sha256"]=sets.map(lambda x:sha256(x.encode()).hexdigest())
        log["added_fields"]=(log.previous_expert.eq(E1) & log.expert_id.eq(E0)).map(
            {True:"h4_large_net_to_turnover",False:""})
        log["removed_fields"]=(log.previous_expert.eq(E0) & log.expert_id.eq(E1)).map(
            {True:"h4_large_net_to_turnover",False:""})
        if flavor=="control_logs_formal":
            log.to_csv(root/f"{flavor}_field_changes.csv.gz",index=False,
                       compression={"method":"gzip","mtime":0})
        else:
            _write_csv(root/f"{flavor}_field_changes.csv",log)
    select=stats.loc[stats.code.str.startswith("G2__control_recent_edge__")]
    for row in select.to_dict("records"):
        bounds=STAGES[row["stage"]]
        _,_,_,frequency,risk,_=row["code"].split("__")
        local=actions.loc[actions.variant.eq(row["code"]) & actions.entry_date.between(*bounds)]
        checks=local.loc[local.scheduled & local.last_decision_date.eq(local.entry_date.dt.strftime("%Y-%m-%d"))]
        base=f"STATIC_E0__{risk}"
        changes=ledger_runs.changes(root,row["stage"],row["code"],base,row["fee"],bounds)
        rows.append({**row,"frequency":frequency,"risk":risk,"relative_to":base,
                     "scheduled_calendar_checks":int(local.scheduled.sum()),"actual_checks":len(checks),
                     "hits":int(checks.state_hit.eq(True).sum()),"e1_checks":int(checks.expert_id.eq(E1).sum()),
                     "actual_switches":int(local.actual_switch.sum()),**changes})
    _write_csv(root/"frequency_comparison.csv",pd.DataFrame(rows))


def quant_snapshot(root):
    source=root/"private/isolated_reports"
    for name in SUMMARIES:
        shutil.copyfile(source/name,root/name)
    if (source/"figures").is_dir():
        shutil.copytree(source/"figures",root/"figures",dirs_exist_ok=True)
    _book_index(root)
    _frequency_and_actions(root)
    audit.completion_matrix(root)
