"""Stage-aware information, missingness and order coverage against the true E0."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import pandas as pd

from core.round27.io import write_json
from core.round30_r7_v1.baseline import KEYS,SIG,order,read
from core.round30_r7_v1.diagnostics import group_period,rank_ic,within_day

from .contract import E0,FEATURES,FORMAL,HEADS,NEAR,S0,STAGES


def _daily(task):
    stage,head,pool,fid,frame,controls=task
    h=HEADS[head]
    x=FEATURES[fid]
    rows=[]
    for day,b in frame.groupby("trade_date",sort=True):
        z=b[[x,h.target,*controls]].to_numpy(dtype=float,na_value=np.nan)
        values=z[:,0]
        pair=z[np.isfinite(z[:,:2]).all(axis=1)]
        cond=within_day(z,len(controls))
        raw=rank_ic(pair[:,:2])
        xok=np.isfinite(values)
        rows.append({"stage":stage,"head":head,"pool":pool,"factor":fid,"trade_date":day,"rows":len(b),
                     "finite":int(xok.sum()),"nonzero":int((xok&(values!=0)).sum()),
                     "valid_label_rows":int(np.isfinite(z[:,1]).sum()),"raw_ic":raw,"common_ic":cond[0],
                     "conditional_ic":cond[1],"common_rows":cond[2],"equal_day_label":b[h.target].mean()})
    return rows


def _period_tables(d,out):
    chunks=[]
    cols=["stage","head","pool","factor"]
    for label,fmt in (("phase",None),("year","%Y"),("month","%Y-%m")):
        d["period"]=d.trade_date.dt.strftime(fmt) if fmt else "all"
        s=d.groupby(cols+["period"]).agg(rows=("rows","sum"),finite=("finite","sum"),nonzero=("nonzero","sum"),
            valid_labels=("valid_label_rows","sum"),raw_rank_ic=("raw_ic","mean"),raw_days=("raw_ic","count"),
            common_ic=("common_ic","mean"),common_days=("common_ic","count"),
            conditional_ic=("conditional_ic","mean"),conditional_days=("conditional_ic","count"),days=("trade_date","size"),
            common_rows=("common_rows","sum"),equal_day_label=("equal_day_label","mean")).reset_index()
        s["granularity"]=label
        chunks.append(s)
    fixed=list(group_period(d,"trade_date"))
    for kind,p,g in fixed:
        if kind!="fixed_segment":
            continue
        s=g.groupby(cols).agg(rows=("rows","sum"),finite=("finite","sum"),nonzero=("nonzero","sum"),
              valid_labels=("valid_label_rows","sum"),raw_rank_ic=("raw_ic","mean"),raw_days=("raw_ic","count"),
              common_ic=("common_ic","mean"),common_days=("common_ic","count"),conditional_ic=("conditional_ic","mean"),
              conditional_days=("conditional_ic","count"),days=("trade_date","size"),common_rows=("common_rows","sum"),
              equal_day_label=("equal_day_label","mean")).reset_index()
        chunks.append(s.assign(granularity=kind,period=p))
    x=pd.concat(chunks,ignore_index=True)
    x["fraction_finite"]=x["finite"]/x["rows"]
    x["fraction_nonzero"]=x["nonzero"]/x["rows"]
    x["unestimable_conditional_days"]=x["days"]-x["conditional_days"]
    x.to_csv(out,index=False)


def layers(root,stage,case):
    start,end=STAGES[stage]
    path=root/"private/strategies"/case
    p=order(pd.read_parquet(path/"pre_risk_fused.parquet").query("signal_date >= @start and signal_date <= @end"))
    top=p.groupby("signal_date").head(2).copy()
    top["selection_rank"]=top.groupby("signal_date").cumcount()+1
    risk=pd.read_parquet(path/"daily_risk.parquet")
    active=top.merge(risk[["signal_date","allocation_multiplier"]],on="signal_date",validate="many_to_one").query("allocation_multiplier>0")
    book=root/stage/"books"/S0/case
    buy=pd.read_parquet(book/"orders.parquet").query("side=='buy'")
    return {"TOP2":top[SIG+["selection_rank"]],"CLEAN_RISK_ACTIVE":active[SIG+["selection_rank"]],
            "PLANNED":buy[SIG+["selection_rank"]],
            "ACTUALLY_FILLED":buy.loc[buy["status"].eq("FILLED"),SIG+["selection_rank"]]}


def evidence(project,root,status):
    marker=root/"audit/factor_diagnostics.json"
    if marker.exists():
        return
    e0=[]
    for h in HEADS:
        p=pd.read_parquet(root/"private/scopes"/f"{h}_base.parquet")
        e0.append(p.rename(columns={"signal_date":"trade_date","score":f"e0_{h}"}))
    controls=e0[0].merge(e0[1],on=KEYS,how="outer",validate="one_to_one",indicator=True)
    if not controls["_merge"].eq("both").all():
        raise AssertionError("E0 head controls share unequal keys")
    combined=pd.read_parquet(root/"private/strategies"/E0/"pre_risk_fused.parquet").rename(columns={"signal_date":"trade_date","score":"e0_fused"})
    x=controls.drop(columns="_merge").merge(combined,on=KEYS,how="outer",validate="one_to_one")
    tasks=[]; cover=[]; reasons=[]; overlap=[]
    for fid in ("P1","P2","P3"):
        if status[fid]!="COMPLETE":
            continue
        feature=FEATURES[fid]
        bank=pd.read_parquet(root/"factors"/f"{fid}.parquet")
        use=[feature,"status",*[v for v in NEAR[fid] if v in bank]]
        for name,head in HEADS.items():
            aliases=list(dict.fromkeys(["g1_ret_5","g_prim_px_vol_corr",head.target,head.label_end_column]))
            panel=pd.read_parquet(root/"data"/f"{name}_candidates.parquet",columns=KEYS+aliases)
            panel=panel.merge(bank[KEYS+use],on=KEYS,how="left",validate="one_to_one").merge(x,on=KEYS,how="left",validate="one_to_one")
            for stage,(start,end) in STAGES.items():
                z=panel.loc[panel.trade_date.between(start,end)].copy()
                z.loc[z[head.label_end_column].isna()|z[head.label_end_column].gt(end),head.target]=np.nan
                subsets={"ALL":z,"FACTOR_VALID":z.loc[z[feature].notna()],"GAP_ELIGIBLE":z.loc[z.e0_fused.notna()]}
                base_controls=["e0_five","e0_ten"]
                for pool,v in subsets.items():
                    c=(["e0_fused"] if pool=="GAP_ELIGIBLE" else base_controls)+NEAR[fid]
                    tasks.append((stage,name,pool,fid,v[["trade_date",feature,head.target,*c]],c))
                    if pool=="ALL" and name=="five":
                        for g,p,m in group_period(v,"trade_date"):
                            for reason,t in m.status.value_counts(dropna=False).items():
                                reasons.append({"factor":fid,"stage":stage,"granularity":g,"period":p,"reason":reason,"rows":int(t)})
                    for ref in c:
                        a=v[[feature,ref]].dropna().to_numpy()
                        overlap.append({"stage":stage,"head":name,"pool":pool,"factor":fid,"control":ref,
                                        "paired_rows":len(a),"spearman":rank_ic(a)})
                cases=[E0,*[case for case,(f,_) in FORMAL.items() if f==fid]]
                for case in cases:
                    for pool,order_frame in layers(root,stage,case).items():
                        a=order_frame.rename(columns={"signal_date":"trade_date"}).merge(z,on=KEYS,validate="one_to_one")
                        for gran,period,b in group_period(a,"trade_date"):
                            for rank in (0,1,2):
                                m=b if rank==0 else b.loc[b.selection_rank.eq(rank)]
                                if m.empty:
                                    continue
                                valid=m[feature].notna()
                                labels=m[head.target]
                                cover.append({"stage":stage,"head":name,"factor":fid,"experiment":case,"pool":pool,
                                              "granularity":gran,"period":period,"rank":rank,"rows":len(m),
                                              "finite":int(valid.sum()),"nonzero":int((valid&m[feature].ne(0)).sum()),
                                              "label_rows":int(labels.notna().sum()),"equal_day_label":m.groupby("trade_date")[head.target].mean().mean()})
    rows=[]
    with ProcessPoolExecutor(max_workers=12,mp_context=get_context("fork")) as pool:
        for r in pool.map(_daily,tasks):
            rows.extend(r)
    root.joinpath("diagnostics").mkdir(exist_ok=True)
    if rows:
        d=pd.DataFrame(rows)
        _period_tables(d,root/"factors/factor_ic_coverage.csv")
        d.to_parquet(root/"private/factor_daily_ic.parquet",index=False)
    pd.DataFrame(cover).to_csv(root/"factors/selection_and_fill_coverage.csv",index=False)
    pd.DataFrame(reasons).to_csv(root/"factors/missing_reasons.csv",index=False)
    pd.DataFrame(overlap).to_csv(root/"factors/control_redundancy.csv",index=False)
    write_json(marker,{"status":"COMPLETE","head_matched_labels":True,"future_labels_ignored":True,
               "r7_controls":["e0_five","e0_ten","actual post-gap pre-risk e0_fused"],"small_sample":"NaN and valid-day counts","factor_status":status})
