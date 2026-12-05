"""Document the original Top1 audit and controlled EAR information."""
import numpy as np
import pandas as pd

from core.round30_r7_v1.analysis import lot_identity
from core.round30_r7_v1.baseline import KEYS,fit_panel
from core.round30_r7_v1.diagnostics import group_period,rank_ic,within_day
from core.round7.contract import FIVE_HEAD,TEN_HEAD

from .contract import E0,FEATURES,FORMAL,S0,STAGES
from .diagnostics import book,plan_ids


def old_filled_top1(project,root):
    from core.round30_r7_v1.contract import E0 as e30, ECONOMIC
    from core.round31_r7_v1.contract import E0 as e31, FORMAL as e31_formal

    rows=[]
    for name,e0,variants in (("round30_r7_v1",e30,ECONOMIC),("round31_r7_v1",e31,e31_formal)):
        path=project/"result"/name
        for stage in STAGES:
            gates=pd.read_csv(path/stage/"economic_gate.csv").set_index("experiment")
            base=lot_identity(book(path,stage,e0)).reset_index()
            for x in variants:
                folder=book(path,stage,x)
                if not folder.is_dir():
                    rows.append({"round":name,"stage":stage,"experiment":x,"status":"NO_LEDGER"})
                    continue
                fill=lot_identity(folder).reset_index()
                n=len(plan_ids(base,fill,1))
                m=len(plan_ids(base,fill,2))
                raw=gates.loc[x]
                other=all(str(raw[k]).lower()=="true" for k in ("sharpe_pass","cagr_pass","wealth_pass","drawdown_pass","fee_persistence"))
                outside="ex2024_2025_pass" if name.startswith("round30") else "outside_2024_2025_pass"
                if stage.startswith("stage1"):
                    other &= str(raw[outside]).lower()=="true"
                rows.append({"round":name,"stage":stage,"experiment":x,"filled_top1_days":n,"filled_top2_days":m,
                    "old_top1_gate_pass":n>0,"economic_if_apply_original_top1":bool(other and n>0),
                    "original_published_gate":raw.stage_gate,"status":"ARCHIVE_AUDIT_NOT_A_RECLASSIFICATION"})
    pd.DataFrame(rows).to_csv(root/"audit/old_filled_top1_gate.csv",index=False)


def ear_evidence(root):
    f=pd.read_parquet(root/"factors/Q1.parquet")
    value=FEATURES["Q1"]
    v=f[value].notna()
    f["valid"]=v
    f["active"]=f.status.eq("EAR_ACTIVE")
    f["numeric_nonzero"]=v&f[value].ne(0)
    f["zero"]=v&f[value].eq(0)
    f["pending"]=f.status.eq("PENDING")
    stats=f.groupby(f.trade_date.dt.year).agg(stock_days=("valid","size"),valid=("valid","sum"),active=("active","sum"),
          numeric_nonzero=("numeric_nonzero","sum"),zero=("zero","sum"),pending=("pending","sum"))
    for k in ("valid","active","numeric_nonzero","zero","pending"):
        stats[f"{k}_rate"]=stats[k]/stats.stock_days
    stats.to_csv(root/"factors/ear_coverage_rates_by_year.csv")
    train=pd.read_parquet(root/"data/five_train.parquet")
    train_coverage=[]
    for year in range(2018,2027):
        d=fit_panel(FIVE_HEAD,train,year)[KEYS].merge(f,on=KEYS,how="left",validate="one_to_one")
        train_coverage.append({"prediction_year":year,"row_count":len(d),"finite":int(d[value].notna().sum()),
                               "true_active_events":int(d.active.fillna(False).sum()),"pending":int(d.pending.fillna(False).sum())})
    pd.DataFrame(train_coverage).to_csv(root/"factors/ear_train_coverage.csv",index=False)
    e0=pd.read_parquet(root/"private/strategies"/E0/"pre_risk_fused.parquet").rename(columns={"signal_date":"trade_date","score":"e0_fusion"})
    heads=[]
    for h in (FIVE_HEAD,TEN_HEAD):
        a=pd.read_parquet(root/"private/scopes"/f"{h.name}_base.parquet").rename(columns={"signal_date":"trade_date","score":"e0_head"})
        p=pd.read_parquet(root/f"data/{h.name}_candidates.parquet",columns=KEYS+[h.target,h.label_end_column])
        heads.append((h,p.merge(a,on=KEYS,how="left",validate="one_to_one").merge(
                      e0,on=KEYS,how="left",validate="one_to_one").merge(f,on=KEYS,how="left",validate="one_to_one")))
    inference,coverage,near=[],[],[]
    for stage,(start,end) in STAGES.items():
        for h,frame in heads:
            frame=frame.query("trade_date>=@start and trade_date<=@end").copy()
            frame[h.target]=frame[h.target].where(frame[h.label_end_column].le(pd.Timestamp(end)))
            for pool,s,c in (("all_scored",frame.loc[frame.e0_head.notna()],["e0_head","ret20","age_after_b"]),
                ("gap_eligible",frame.loc[frame.e0_fusion.notna()],["e0_head","e0_fusion","ret20","age_after_b"])):
                daily=[]
                for day,group in s.groupby("trade_date"):
                    z=group[[value,h.target,*c]].to_numpy(float,na_value=np.nan)
                    valid=np.isfinite(z[:,:2]).all(axis=1)
                    raw=rank_ic(z[valid,:2])
                    common,conditional,n=within_day(z,len(c))
                    daily.append({"date":day,"raw":raw,"same_sample":common,"conditional":conditional,
                                  "pairs":int(valid.sum()),"conditioned_pairs":n})
                d=pd.DataFrame(daily)
                for gran,p,window in group_period(d,"date"):
                    inference.append({"stage":stage,"head":h.name,"pool":pool,"controls":"+".join(c),"period":p,"granularity":gran,
                        "days":len(window),"pairs":int(window.pairs.sum()),"conditioned_pairs":int(window.conditioned_pairs.sum()),
                        **{k:window[k].mean() for k in ("raw","same_sample","conditional")},
                        **{f"{k}_eligible_days":int(window[k].count()) for k in ("raw","same_sample","conditional")}})
                for column in ("e0_head","e0_fusion","ret20","age_after_b"):
                    z=s[[value,column]].dropna()
                    near.append({"stage":stage,"head":h.name,"pool":pool,"control":column,"rows":len(z),"spearman":rank_ic(z.to_numpy())})
        for code in (E0,*FORMAL):
            p=book(root,stage,code)
            if not p.is_dir():
                continue
            arr=pd.read_parquet(p/"orders.parquet").query("side=='buy'")
            for level,part in (("planned",arr),("filled",arr.loc[arr.status.eq("FILLED")])):
                g=part[["signal_date","instrument_id","selection_rank"]].rename(columns={"signal_date":"trade_date"}).merge(
                    f[KEYS+[value,"status","active"]],on=KEYS,validate="many_to_one",how="left")
                for rank,t in [("ALL",g),*g.groupby("selection_rank")]:
                    coverage.append({"stage":stage,"experiment":code,"scope":level,"rank":rank,"rows":len(t),
                        "finite_ear":int(t[value].notna().sum()),"true_active_ear":int(t.active.fillna(False).sum())})
    blocked = pd.read_parquet(root/"factors/Q2.parquet")
    q = blocked.groupby(blocked.trade_date.dt.year).size().rename("rows_unknown").to_frame()
    q = q.assign(verified_rows=0,admitted_independent_events=0,verified_nonzero_rows=0,
                 coverage_status="UNKNOWN_VINTAGES",verified_fraction=0.)
    q.to_csv(root/"factors/unlock_coverage_by_year.csv")
    demand=[]
    for st in STAGES:
        path=book(root,st,E0)
        arr=pd.read_parquet(path/"orders.parquet").query("side=='buy'")
        for pool,z in (("E0_TOP2_PLAN",arr),("E0_ACTUAL_FILLS",arr.loc[arr.status.eq("FILLED")])):
            for yr,w in z.groupby(z.signal_date.dt.year):
                demand.append({"stage":st,"year":yr,"sample":pool,"rows":len(w),"known_schedule_rows":0,
                               "known_nonzero_rows":0,"unknown_rows":len(w),"source_status":"BLOCKED_DATA"})
    pd.DataFrame(demand).to_csv(root/"factors/unlock_top2_and_fill_coverage.csv",index=False)
    for name,rows in (("ear_conditional_information",inference),("ear_score_ret20_age_links",near),
                      ("ear_top2_and_fills",coverage)):
        pd.DataFrame(rows).to_csv(root/"factors"/f"{name}.csv",index=False)
