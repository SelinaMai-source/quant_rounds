"""Sanitized cross-repository artifacts from immutable campaign checkpoints."""
from collections import Counter
from hashlib import sha256
import sqlite3

import pandas as pd

from coalpha.state import file_hash, read
from core.round27.io import write_json, write_text
from . import audit


def summarize(root, credentials, status, reason=""):
    out=root/"private/discovery"
    all_trials=[read(x) for x in sorted((out/"trials").glob("*.json"))]
    adjudicated={r["id"] for r in all_trials}
    pending=[read(x) for x in sorted((out/"received").glob("*.json")) if x.stem not in adjudicated]
    confirmations=[read(x) for x in sorted((root/"private/confirmation_records").glob("*.json"))]
    development=[read(x) for x in sorted((root/"private/frozen").glob("[0-9]*.json"))]
    count=Counter(x["status"] for x in all_trials)
    actual_generated=sum(any(isinstance(a.get("payload"),dict) and isinstance(a["payload"].get("code"),str)
                              for a in x["attempts"]) for x in all_trials)
    pending_with_code=sum(isinstance(r.get("payload"),dict) and isinstance(r["payload"].get("code"),str)
                          for r in pending)
    accepted=sorted({item for row in confirmations for item in row["accepted"]})
    native=sum(x["logical_accounts"] for x in confirmations)
    snapshot={"status":status,"reason":reason,"target_accepted":50,"research_qualified":len(accepted),
              "actual_proposals":actual_generated+pending_with_code,"trial_slots":len(all_trials)+len(pending),
              "adjudicated_trials":len(all_trials),"awaiting_audit":len(pending),"trial_status":dict(count),
              "dev_qualified":sum(len(b["frozen"]) for b in development),"frozen_batches":len(development),
              "confirmed_batches":len(confirmations),"candidate_formal_logical_accounts":native,
              "completed_discovery_batches":len(list((out/"batches").glob("*.json")))}
    write_json(root/"campaign_progress.json",snapshot)
    write_json(root/"qualified_registry.json",{"target":50,"factors":accepted,"status":status,
                                               "scope":"retrospective research; shadow validation tracked separately"})
    joined=[]
    for item in all_trials:
        x={f:item.get(f) for f in ("id","status","family","layers","parents","intended_operation","request","reason",
                                   "mechanism","ast_hash","code_sha256","dependency_sessions")}
        x["development"]=item.get("development",[])
        joined.append(x)
    joined.extend({key:r.get(key) for key in ("id","family","parents","intended_operation","request")} |
                  {"status":"GENERATED_PENDING_AUDIT"} for r in pending)
    if joined:
        write_text(root/"attempt_registry.csv",pd.DataFrame(joined).to_csv(index=False))
    observed=[]
    for path in sorted((out/"api").glob("*.json")):
        x=read(path)
        receipt=x["receipt"]
        observed.append({"request":x["request"],"started":x["started"],"finished":x["finished"],
                         "model_requested":x["model_requested"],"model":receipt.get("model"),
                         "endpoint_id":x["endpoint_id"],"prompt_sha256":x["prompt_sha256"],
                         "response_sha256":x["response_sha256"],"input_tokens":receipt.get("input_tokens",0),
                         "cached_input_tokens":receipt.get("cached_input_tokens",0),
                         "output_tokens":receipt.get("output_tokens",0),"response_id_verified":bool(receipt.get("response_id")),
                         "request_hash":receipt.get("request_hash"),
                         "response_id_sha256":sha256(str(receipt["response_id"]).encode()).hexdigest()
                            if receipt.get("response_id") else None,
                         "status":receipt.get("finish_reason")})
    for err in sorted((out/"api_errors").glob("*.json")):
        x=read(err)
        observed.append({key:x.get(key) for key in ("request","started","endpoint_id","prompt_sha256","status","reason")})
    costs={"complete":0,"unpriced":0,"input_total":0,"output_total":0,"transport_rejections":0}
    if observed:
        try:
            path=credentials/".local/billing.sqlite3"
            with sqlite3.connect(f"file:{path}?mode=ro",uri=True) as db:
                data=list(db.execute("SELECT state,cost FROM requests WHERE bucket=?",("round35_state",)))
            costs["transport_rejections"]=sum(r[0] in ("rate_limited","rejected") for r in data)
            costs["complete"]=sum(r[0]=="done" for r in data)
            costs["unpriced"]=sum(r[0]=="done" and r[1] is None for r in data)
            priced=[r[1] for r in data if r[0]=="done" and r[1] is not None]
            costs["known_cost_cny"]=sum(priced)/1e6 if priced else None
        except (OSError,sqlite3.Error):
            costs["ledger_read_failed"]=True
    costs["input_total"]=sum(x.get("input_tokens",0) for x in observed)
    costs["cached_input_total"]=sum(x.get("cached_input_tokens",0) for x in observed)
    costs["output_total"]=sum(x.get("output_tokens",0) for x in observed)
    write_json(root/"api_audit.json",{"shared_role_ledger_includes_prior_pilot":True,
              "verified_campaign_replies":sum(bool(x.get("response_id_verified")) for x in observed),
              "transport_and_usage":costs,"records":observed,"provider_pricing_from_real_receipt":False})
    root0=root/"legacy_pilot.json"
    diagnostic=read(root0) if root0.is_file() else {}
    lines=["# Round35 因子 V2 补齐进度","",
           f"严格研究合格 {len(accepted)}/50。状态为 `{status}`。",
           f"已归档 {snapshot['actual_proposals']} 条有源码的提案，"
           f"完成 {len(all_trials)} 条技术审计，另有 {len(pending)} 条待审，"
           f"完成 {snapshot['completed_discovery_batches']} 批发现和 {len(confirmations)} 批确认。"
           f"正式候选逻辑账户已完成 {native} 份。",
           "本轮采用冻结 G2 与原生 Stock 引擎。2018–2021 为开发，2022–2023 为筛选，"
           "2024–2025 为历史复核，2026 截至 11 月 30 日为既有数据延伸复核。",""]
    if reason:
        lines.append("当前阻塞为 "+reason+"。")
    if diagnostic:
        lines.append("已独立复现旧公式四费档。G0 和 G2 的检查、命中、E1 选择和相邻实际切换使用独立字段。")
    lines+=["","[核销](completion_matrix.md) · [开发试验](attempt_registry.csv)"
            " · [合格库](qualified_registry.json) · [审计](api_audit.json) · [研究合同](preregistration.json)"]
    write_text(root/"REPORT.md","\n".join(lines)+"\n")
    audit.completion_matrix(root)
    return snapshot
