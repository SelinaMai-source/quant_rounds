"""Small, predeclared conditional-ranking and Ten mechanism checks."""
import numpy as np
import pandas as pd

from coalpha.state import freeze
from core.round27.io import write_json, write_parquet, write_text
from core.round30_r7_v1.baseline import KEYS, SIG, apply_state, fuse, scale
from core.round30_r7_v1.contract import COSTS, digest
from core.round34_r7_v1 import accounts
from core.round35_r7_v1.contract import E0, HEADS, S0, STAGES
from core.round35_r7_v1.experts import run_books
from core.round7.risk import auction_and_style

from . import ledger_runs as ledger, research
from .preparation import materialize

HEAD_MAP={"flow_payoff":("five","h4_large_net_to_turnover"),
          "input_stability":("five","h4_large_net_to_turnover"),
          "seal_payoff":("ten","fb_close_seal_streak_norm")}


def ten_decision(legacy,root):
    trace=[]
    for head in [x for x in HEADS if x.name=="ten"]:
        for field in head.features:
            code=f"ten_drop_{field}"
            diffs=[]
            whole=[]
            for year in range(2018,2022):
                stage=f"year_{year}"
                a,b=(ledger.nav(legacy,stage,c,S0) for c in (code,E0))
                assert a.trade_date.equals(b.trade_date)
                diffs.append(float(a.total_asset.iloc[-1]-b.total_asset.iloc[-1]))
                whole.extend(a.daily_return-b.daily_return)
            grade=research.bootstrap(whole,20,4000)
            trace.append({"field":field,"native_independent_annual_delta":diffs,"ci":grade,
                          "supported":all(d>0 for d in diffs) and grade["low"] is not None and grade["low"]>0})
    good=[x for x in trace if x["supported"]]
    selected=min(good,key=lambda x:(-min(x["native_independent_annual_delta"]),x["field"]),default=None)
    status="TEN_EXTENSION_NOT_SUPPORTED" if selected is None else "TEN_DEVELOPMENT_E2_SUPPORTED"
    freeze(root/"ten_extension.json",{"status":status,"candidate":selected,"development_only":True,
                                     "requirement":"all four standalone development years positive and lower paired bound positive",
                                     "diagnostics":trace})
    return selected


def choose(root, batch):
    out=root/"private/discovery"
    ids=out/"batches"/f"{batch:05d}.json"
    from core.round30_r7_v1.baseline import read
    source=sorted((out/"trials").glob(f"b{batch:05d}-g0-*.json"))
    if len(source)!=18:
        raise ValueError("The first full development generation is required to freeze ranking representatives")
    records=[read(path) for path in source]
    candidates=[x for x in records if x["status"]=="NUMERIC_PIT_VALID" and
                len(x.get("development",[]))==2 and all(row["pass"] for row in x["development"])]
    selection=[]
    for candidate in sorted(candidates,key=research._rank):
        if candidate["family"] not in {x["family"] for x in selection}:
            selection.append(candidate)
        if len(selection)==2:
            break
    path=root/"private/alternative_freeze.json"
    if not path.exists():
        freeze(path,{"source_batch":batch,"source_generation":"initial","selected":selection,"only_pre2022":True})
    return read(path)["selected"]


def run(repo,legacy,root,credentials,batch,workers):
    selected=choose(root,batch)
    if not selected:
        write_json(root/"conditional_rank_status.json",{"status":"NO_DEVELOPMENT_REPRESENTATIVE","configs":0})
        return
    current=materialize(legacy,root,development=False)
    state=pd.read_parquet(current/"state.parquet")
    opened=pd.read_parquet(legacy/"data/risk_panel.parquet")
    context=pd.read_parquet(legacy/"data/context.parquet")
    original=pd.read_parquet(legacy/"private/strategies"/E0/"daily_risk.parquet")
    profiles={head.name:head for head in HEADS}
    base={head.name:pd.read_parquet(legacy/f"private/scopes/{head.name}_base.parquet") for head in HEADS}
    shared=auction_and_style(opened)
    plans={}
    for state_row in selected:
        key=state_row["id"]
        values=research._feature(root,credentials,state,state_row)
        head_name,field=HEAD_MAP[state_row["family"]]
        profile=profiles[head_name]
        s=state[["date","signal_date"]].merge(values,on="date",validate="one_to_one").set_index("signal_date").value
        for mode in ("RAW","INTERACTION"):
            panels=[pd.read_parquet(legacy/f"data/{head_name}_{which}.parquet",columns=KEYS+[field])
                    for which in ("train","candidates")]
            union=pd.concat(panels,ignore_index=True).drop_duplicates()
            if union.duplicated(KEYS).any():
                raise ValueError("Conditional interaction source values differ between fit and forecast archives")
            k=f"v2_{mode.lower()}_value"
            union[k]=union.trade_date.map(s)
            if mode=="INTERACTION":
                union[k]=union[k]*union[field]
            model=f"v2_{mode.lower()}_{key}_{head_name}"
            preds,proof=accounts.refit_head(repo,root,profile,profile.features,{k:union.set_index(KEYS)[k]},
                                            model,2018,2026,evaluation_labels=False)
            alpha=base|{head_name:preds}
            combined=fuse(alpha["five"],alpha["ten"],opened[SIG+["d1_open_gap"]])
            # Keep the proven historical developing path through 2021.
            baseline=pd.read_parquet(legacy/"private/strategies"/E0/"pre_risk_fused.parquet")
            combined=pd.concat([baseline.loc[baseline.signal_date.lt("2022-01-01")],
                                combined.loc[combined.signal_date.ge("2022-01-01")]],ignore_index=True)
            write_json(root/f"private/alternatives/{model}/training.json",proof)
            for risk in ("fixed","top2"):
                signals=apply_state(combined,original) if risk=="fixed" else scale(combined,context,shared)[0]
                ident=f"{model}__{risk.upper()}"
                plans[ident]=(signals,{"model_identity":digest(proof),"risk":risk,"mode":mode,"head":head_name,"field":field})
    matrix={stage:{fee:list(plans) for fee in COSTS} for stage in STAGES}
    run_books(root,STAGES,plans,matrix,workers,True)
    rows=[]
    for stage,bounds in STAGES.items():
        for fee in COSTS:
            for code in plans:
                base_code="STATIC_E0__"+code.rsplit("__",1)[-1]
                use=base_code if ledger.receipt(root,stage,base_code,fee).is_dir() else None
                data=ledger.account_metrics(root,stage,code,fee,bounds,comparator=use)
                rows.append((data[0] if use else data)|plans[code][1])
    target=root/"private/isolated_reports"
    write_text(target/"conditional_rank_accounts.csv",pd.DataFrame(rows).to_csv(index=False))
    write_json(root/"conditional_rank_status.json",{"status":"EXPLORATORY_COMPLETE","head_configs":len(plans)//2,
                                                 "accounts":len(rows),"counted_as_route":False})
