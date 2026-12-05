"""Trace R7 from opportunities through realized cash, with separate head evidence."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from core.round27.io import write_json
from core.round28.train import fill_diagnostic_labels
from core.round30.contract import DIRECTIONS
from core.stock_readonly import sha256_file

from .baseline import KEYS, SIG, YEARS, fit_panel, order, read
from .contract import ATTRIBUTION_CONTROL, BRIDGE, E0, ECONOMIC, FEATURES, HEADS, MATRIX, S0, STAGES

RETURNS=["before_entry_raw","official_open_gap","after_entry_raw","five_net","ten_net","realized_net"]
BLOCKS={"2018-2023":("2018-01-01","2023-12-31"),"2024-2025":("2024-01-01","2025-12-31"),
        "2026-01_to_06":("2026-01-01","2026-06-30"),"2026-07_to_11":("2026-07-01","2026-11-30")}


def group_period(frame,col):
    yield "stage","all",frame
    for label,fmt in (("year","%Y"),("month","%Y-%m")):
        for period,block in frame.groupby(frame[col].dt.strftime(fmt),sort=True):
            yield label,period,block
    for period,dates in BLOCKS.items():
        block=frame.loc[frame[col].between(*dates)]
        if len(block):
            yield "fixed_segment",period,block


def raw_states(root,stage):
    start,end=STAGES[stage]
    base=pd.read_parquet(root/"data/ten_candidates.parquet").query("trade_date >= @start and trade_date <= @end")
    outcomes=pd.read_parquet(HEADS["ten"].panel_dir/"candidate_panel.parquet",columns=KEYS+["label_exit_rule_reason"])
    if end>=BRIDGE:
        late,_=fill_diagnostic_labels(base,root)
        outcomes=pd.concat([outcomes,late[KEYS+["label_exit_rule_reason"]]],ignore_index=True)
    base=base.merge(outcomes,on=KEYS,how="left",validate="one_to_one")
    five=pd.read_parquet(root/"data/five_candidates.parquet",columns=KEYS+["label_e2_net","next2_date"]).query("trade_date >= @start and trade_date <= @end")
    base=base.drop(columns=["label_e2_net","next2_date"],errors="ignore").merge(five,on=KEYS,validate="one_to_one")
    op=pd.read_parquet(root/"data/opening_quotes.parquet")
    base=base.merge(op,on=KEYS,validate="one_to_one")
    q=pd.read_parquet(root/"data/market.parquet",columns=KEYS+["close"],filters=[("trade_date",">=",pd.Timestamp(start)),("trade_date","<=",pd.Timestamp(end))])
    q=q.set_index(KEYS,verify_integrity=True)["close"]
    base["D_close"]=q.reindex(pd.MultiIndex.from_frame(base[KEYS])).to_numpy()
    base["exit_close"]=q.reindex(pd.MultiIndex.from_frame(base[["actual_exit_date","instrument_id"]])).to_numpy()
    entry=base["entry_date"].le(end)
    base["five_status"]=np.select([base["next2_date"].gt(end)|base["label_reject_reason"].eq("insufficient_horizon"),
                                  base["label_e2_net"].notna()&base["next2_date"].le(end)],["PENDING","KNOWN"],default="MISSING")
    still=base["label_exit_rule_reason"].isin(["no_executable_exit_before_cutoff","sell_limit_up_hold","sell_paused_or_zero_volume","sell_one_price_limit_down"])
    base["ten_status"]=np.select([base["actual_exit_date"].gt(end)|(~entry & base["entry_date"].notna())|still|base["trade_date"].eq(end),
                                  base["label_exit_rule_net"].notna()&base["actual_exit_date"].le(end)],["PENDING","KNOWN"],default="MISSING")
    base["five_net"]=base["label_e2_net"].where(base["five_status"].eq("KNOWN"))
    base["ten_net"]=base["label_exit_rule_net"].where(base["ten_status"].eq("KNOWN"))
    base["before_entry_raw"]=(base["open"]/base["D_close"]-1).where(entry&base["open"].gt(0)&base["D_close"].gt(0))
    base["official_open_gap"]=base["known_gap"].where(entry)
    base["after_entry_raw"]=(base["exit_close"]/base["open"]-1).where(entry&base["open"].gt(0)&base["ten_status"].eq("KNOWN"))
    base["outside_phase_d1"]=(~entry).astype(int)
    base["realized_net"]=np.nan
    return base.rename(columns={"trade_date":"signal_date"})[SIG+RETURNS+["five_status","ten_status","outside_phase_d1"]]


def funnel_scope(frame,stage,level,rank):
    out=[]
    g=frame.groupby("signal_date",sort=True)
    equal=g[RETURNS].mean()
    daily=equal.copy()
    for f in ("five_status","ten_status"):
        for status in ("KNOWN","MISSING","PENDING"):
            daily[f"{f}_{status.lower()}"]=frame[f].eq(status).groupby(frame["signal_date"]).sum()
    daily["observations"]=g.size()
    daily["d1_outside_phase"]=g["outside_phase_d1"].sum()
    for gran,period,cohort in group_period(frame,"signal_date"):
        dates=pd.DatetimeIndex(cohort["signal_date"].unique())
        d=daily.loc[dates]
        new={"stage":stage,"granularity":gran,"period":period,"layer":level,"rank":rank,
             "days":len(d),"rows":len(cohort),"d1_outside_phase":int(d["d1_outside_phase"].sum())}
        for key in ("five_status","ten_status"):
            for state in ("known","missing","pending"):
                new[f"{key}_{state}"]=int(d[f"{key}_{state}"].sum())
        for field in RETURNS:
            x=cohort[field].dropna()
            new[f"{field}_equal_day_mean"]=d[field].mean()
            if field in ("five_net","ten_net","realized_net"):
                new[f"{field}_win"]=x.gt(0).mean() if len(x) else np.nan
                new[f"{field}_mean"]=x.mean()
                qi=np.quantile(x,[.05,.5,.95]) if len(x) else [np.nan]*3
                new.update({f"{field}_{name}":v for name,v in zip(("q05","median","q95"),qi,strict=True)})
        out.append(new)
    return out


def public_records(root,stage,frames):
    target=root/stage
    for name,parts in frames.items():
        q=pd.concat(parts,ignore_index=True)
        for year,x in q.groupby(q["signal_date"].dt.year):
            x.to_csv(target/f"{name}_{year}.csv",index=False,float_format="%.10g")


def funnel(root):
    layers,coverage_rows=[],[]
    factors=pd.read_parquet(root/"factors/factor_panel.parquet",columns=KEYS+list(FEATURES.values())).rename(columns={"trade_date":"signal_date"})
    for stage,(start,end) in STAGES.items():
        base=raw_states(root,stage)
        dir0=root/"private/strategies"/E0
        head=pd.read_parquet(root/"private/scopes/five_base.parquet",columns=SIG).query("signal_date >= @start and signal_date <= @end")
        fusion=pd.read_parquet(dir0/"pre_risk_fused.parquet",columns=SIG).query("signal_date >= @start and signal_date <= @end")
        stable=[part for name,frame in (("01_RAW_CANDIDATES",base),
             ("02_BOTH_HEADS_SCORED",head.merge(base,on=SIG,validate="one_to_one")),
             ("03_GAP_ELIGIBLE",fusion.merge(base,on=SIG,validate="one_to_one")))
             for part in funnel_scope(frame,stage,name,0)]
        public={"s0_trades":[],"s0_risk":[],"s0_rejections":[],"s0_buy_plans":[]}
        for code,(v5,v10) in MATRIX.items():
            book=root/stage/"books"/S0/code
            at=root/"private/strategies"/code
            active=pd.read_parquet(at/"daily_risk.parquet").query("signal_date >= @start and signal_date <= @end")
            d=order(pd.read_parquet(at/"pre_risk_fused.parquet").query("signal_date >= @start and signal_date <= @end")).groupby("signal_date").head(2).copy()
            d["selection_rank"]=d.groupby("signal_date").cumcount()+1
            d=d.merge(active[["signal_date","allocation_multiplier"]],on="signal_date",validate="many_to_one").merge(base,on=SIG,validate="one_to_one")
            buys=pd.read_parquet(book/"orders.parquet").query("side == 'buy'").copy()
            trades=pd.read_parquet(book/"trades.parquet")
            openlots=pd.read_parquet(book/"terminal.parquet")
            eb=buys.merge(base,on=SIG,validate="one_to_one")
            fills=eb.loc[eb["status"].eq("FILLED")]
            filled=trades.assign(realized_net_exit=trades["ret"]).merge(base,on=SIG,validate="one_to_one")
            filled["realized_net"]=filled["realized_net_exit"]
            ending=openlots.merge(base,on=SIG,validate="one_to_one")
            detailed=[("04_TOP2_PRE_RISK",d),("05_ACTIVE_CLEAN_RISK",d.loc[d["allocation_multiplier"].gt(0)]),
                      ("06_PLANNED",eb),("07_FILLED",fills),("07_REJECTED",eb.loc[eb["status"].eq("REJECTED")]),
                      ("07_D1_OUTSIDE_PHASE",eb.loc[eb["status"].eq("OUTSIDE_PHASE")]),
                      ("08_REALIZED",filled),("08_TERMINAL_OPEN",ending)]
            layers.extend({"experiment":code,**z} for z in stable)
            for label,table in detailed:
                ranges=(0,1,2) if "selection_rank" in table else (0,)
                for rank in ranges:
                    view=table if rank==0 else table.loc[table["selection_rank"].eq(rank)]
                    if len(view):
                        layers.extend({"experiment":code,**z} for z in funnel_scope(view,stage,label,rank))
            w=active.assign(experiment=code)
            public["s0_risk"].append(w)
            reason=pd.read_parquet(book/"rejections.parquet")
            reason["signal_date"]=reason["signal_date"].fillna(reason["execution_date"])
            public["s0_rejections"].append(reason[["signal_date","execution_date","instrument_id","event","reason","sleeve_id"]].assign(experiment=code))
            publics = ["signal_date","scheduled_date","execution_date","instrument_id","selection_rank","status","reason",
                       "quantity","price","notional","target_name_budget","allocation_multiplier"]
            public["s0_buy_plans"].append(buys.reindex(columns=publics).assign(experiment=code))
            trade_cols=SIG+["entry_date","actual_exit_date","initial_quantity","entry_price","exit_price","ret","net_pnl","buy_cost",
                            "sell_proceeds","cash_dividend","stamp_tax"]
            trade_rank=buys[SIG+["selection_rank","allocation_multiplier","target_name_budget"]]
            public["s0_trades"].append(trades[trade_cols].merge(trade_rank,on=SIG,validate="one_to_one").assign(experiment=code))
            modes=[(h,v) for h,v in (("five",v5),("ten",v10)) if v in FEATURES]
            for head,fid in modes:
                f=FEATURES[fid]
                table=buys[SIG+["status"]].merge(factors[SIG+[f]],on=SIG,how="left",validate="one_to_one")
                for when,period,part in group_period(table,"signal_date"):
                    filled=part["status"].eq("FILLED")
                    known=part[f].notna()
                    coverage_rows.append({"head":head,"factor":fid,"experiment":code,"stage":stage,"granularity":when,"period":period,
                        "planned_rows":len(part),"planned_factor_finite":int(known.sum()),"filled_rows":int(filled.sum()),
                        "filled_factor_finite":int((filled&known).sum())})
        public_records(root,stage,public)
    table=pd.DataFrame(layers)
    table.to_csv(root/"diagnostics/r7_funnel.csv",index=False)
    table.loc[table["granularity"].ne("month")].to_csv(root/"diagnostics/r7_funnel_fixed.csv",index=False)
    months=table.loc[table["granularity"].eq("month")]
    for yr,part in months.groupby(months["period"].str[:4]):
        part.to_csv(root/f"diagnostics/r7_funnel_month_{yr}.csv",index=False)
    pd.DataFrame(coverage_rows).to_csv(root/"factors/order_coverage.csv",index=False)


def rank_ic(two, minimum=5):
    if len(two)<minimum:
        return np.nan
    ranks=rankdata(two,axis=0)
    centered=ranks-ranks.mean(axis=0)
    scale=np.linalg.norm(centered,axis=0).prod()
    return float(centered[:,0]@centered[:,1]/scale) if scale else np.nan


def within_day(z, control_count):
    good=np.isfinite(z).all(axis=1)
    joint=z[good]
    if len(joint)<max(8,control_count+5):
        return np.nan,np.nan,len(joint)
    common=rank_ic(joint[:,0:2])
    rank=rankdata(joint,axis=0)
    x=np.column_stack([np.ones(len(rank)),rank[:,2:]])
    y=rank[:,0:2]
    resid=y-x@np.linalg.lstsq(x,y,rcond=None)[0]
    r=np.linalg.norm(resid,axis=0).prod()
    cond=float(resid[:,0]@resid[:,1]/r) if np.all(np.std(resid,axis=0)>1e-8) else np.nan
    return common,cond,len(joint)


def _ics(task):
    frame,head,stage,pool=task
    names=ATTRIBUTION_CONTROL.get(pool,[])
    target=HEADS[head].target
    daily,shape=[],[]
    for day,grp in frame.groupby("trade_date",sort=True):
        for fid,factor in FEATURES.items():
            b=grp[[factor,target,*names]].to_numpy(dtype=float,na_value=np.nan)
            visible=np.isfinite(b[:,0])
            selected=b[np.isfinite(b[:,0:2]).all(axis=1),:2]
            raw=rank_ic(selected)
            common,cond,n=within_day(b,len(names)) if names else (np.nan,np.nan,0)
            v=b[visible,0]
            q=np.quantile(v,[0,.01,.5,.99,1]) if len(v) else [np.nan]*5
            ident={"stage":stage,"head":head,"pool":pool,"factor":fid,"trade_date":day}
            daily.append({**ident,"rows":len(b),"observed":len(v),"raw_pairs":len(selected),"common_pairs":n,
                       "raw_ic":raw,"common_raw_ic":common,"conditional_ic":cond,"unique":len(np.unique(v)),
                       "tie_rows":int(sum(c for c in np.unique(v,return_counts=True)[1] if c>1)),
                       **{k:t for k,t in zip(("min","q01","median","q99","max"),q,strict=True)}})
            if len(selected)>=5 and len(np.unique(selected[:,0]))>1:
                aligned=selected[:,0]*DIRECTIONS[factor]
                bins=np.minimum(5,np.ceil(rankdata(aligned,method="average")*5/len(selected))).astype(int)
                top=aligned>=np.sort(aligned)[-2]
                for box in np.unique(bins):
                    ret=selected[bins==box,1]
                    shape.append({**ident,"bin":str(box),"n":len(ret),"label":ret.mean()})
                shape.append({**ident,"bin":"TOP2_INCLUDING_TIES","n":int(top.sum()),"label":selected[top,1].mean()})
    return daily,shape


def correlations(frame,stage,name,pool):
    pairs=[]
    base=HEADS[name]
    for gran,period,part in group_period(frame,"trade_date"):
        if gran not in ("stage","year","fixed_segment"):
            continue
        for factor,col in FEATURES.items():
            for old in [*base.features,*ATTRIBUTION_CONTROL["pre_gap"],"e0_fused"]:
                x=part[[col,old]].dropna().to_numpy(dtype=float)
                pairs.append({"stage":stage,"head":name,"pool":pool,"granularity":gran,"period":period,"factor":factor,
                              "reference":old,"pair_rows":len(x),"spearman":rank_ic(x)})
    return pairs


def model_coverage(root):
    fs=pd.read_parquet(root/"factors/factor_panel.parquet")
    rows=[]
    for name,head in HEADS.items():
        hist=pd.read_parquet(root/"data"/f"{name}_train.parquet").merge(fs,on=KEYS,how="left",validate="one_to_one")
        fore=pd.read_parquet(root/"private"/f"{name}_diagnostic_panel.parquet").dropna(subset=list(head.features))
        for y in YEARS:
            for sample,x in (("TRAIN",fit_panel(head,hist,y)),("PREDICT",fore.loc[fore["trade_date"].dt.year.eq(y)])):
                fields=list(FEATURES.values())
                for grp,period,cohort in group_period(x,"trade_date"):
                    counts=cohort[fields].notna().sum()
                    for code,f in FEATURES.items():
                        rows.append({"head":name,"forecast_year":y,"phase":"historical" if y<2026 else "extension",
                                     "sample":sample,"granularity":grp,"period":period,"factor":code,"rows":len(cohort),
                                     "finite":int(counts[f]),"available_fraction":counts[f]/len(cohort)})
    pd.DataFrame(rows).to_csv(root/"factors/model_sample_coverage.csv",index=False)


def factor_evidence(root,workers):
    tasks,rho=[],[]
    two=[]
    for h in HEADS:
        p=root/"private/scopes"/f"{h}_base.parquet"
        two.append(pd.read_parquet(p).rename(columns={"signal_date":"trade_date","score":f"e0_{h}"}))
    oof=two[0].merge(two[1],on=KEYS,how="outer",validate="one_to_one",indicator=True)
    if not oof["_merge"].eq("both").all():
        raise AssertionError("E0 head panels differ")
    fusion=pd.read_parquet(root/"private/strategies"/E0/"pre_risk_fused.parquet").rename(columns={"signal_date":"trade_date","score":"e0_fused"})
    controls=oof.drop(columns="_merge").merge(fusion,on=KEYS,how="left",validate="one_to_one")
    for name,head in HEADS.items():
        raw=pd.read_parquet(root/"private"/f"{name}_diagnostic_panel.parquet").merge(controls,on=KEYS,how="left",validate="one_to_one")
        for stage, dates in STAGES.items():
            full=raw.loc[raw["trade_date"].between(*dates)].copy()
            full.loc[full[head.label_end_column].gt(dates[1])|full[head.label_end_column].isna(),head.target]=np.nan
            for pool,z in (("raw",full),("pre_gap",full.loc[full["e0_five"].notna()&full["e0_ten"].notna()]),
                                  ("eligible_gap",full.loc[full["e0_fused"].notna()])):
                keep=["trade_date",head.target,*FEATURES.values(),*ATTRIBUTION_CONTROL.get(pool,[])]
                tasks.append((z[keep],name,stage,pool))
                if pool!="raw":
                    rho.extend(correlations(z,stage,name,pool))
    raw,shape=[],[]
    with ProcessPoolExecutor(max_workers=min(workers,12),mp_context=get_context("fork")) as pool:
        for d,q in pool.map(_ics,tasks):
            raw.extend(d)
            shape.extend(q)
    d,q=pd.DataFrame(raw),pd.DataFrame(shape)
    group=["stage","head","pool","factor"]
    for label,fmt in (("stage",None),("year","%Y"),("month","%Y-%m")):
        keys=group.copy()
        if fmt:
            keys.append("period")
            for df in (d,q):
                df["period"]=df["trade_date"].dt.strftime(fmt)
        stats=d.groupby(keys).agg(rows=("rows","sum"),observed=("observed","sum"),raw_pairs=("raw_pairs","sum"),
             common_pairs=("common_pairs","sum"),raw_ic=("raw_ic","mean"),common_sample_ic=("common_raw_ic","mean"),
             conditional_ic=("conditional_ic","mean"),valid_raw_days=("raw_ic","count"),valid_common_days=("common_raw_ic","count"),
             valid_conditional_days=("conditional_ic","count"),tie_rows=("tie_rows","sum"),days=("trade_date","size"),
             extreme_min=("min","min"),mean_daily_q01=("q01","mean"),mean_daily_median=("median","mean"),
             mean_daily_q99=("q99","mean"),extreme_max=("max","max")).reset_index()
        stats["missing"]=stats["rows"]-stats["observed"]
        stats["conditional_unavailable_days"]=stats["days"]-stats["valid_conditional_days"]
        stats.to_csv(root/f"factors/factor_evidence_{label}.csv",index=False)
        q.groupby(keys+["bin"]).agg(observations=("n","sum"),valid_days=("trade_date","size"),
                                    equal_day_net_return=("label","mean")).to_csv(root/f"factors/tie_aware_quantiles_{label}.csv")
    pd.DataFrame(rho).to_csv(root/"factors/redundancy.csv",index=False)
    d.to_parquet(root/"private/factor_evidence_daily.parquet",index=False)


def evidence(root,workers,resume):
    proof=root/"audit/diagnostics_verification.json"
    account_version=sha256_file(root/"audit/accounts.json")
    if resume and proof.exists() and read(proof)["account_version"]==account_version:
        return
    funnel(root)
    model_coverage(root)
    factor_evidence(root,workers)
    write_json(proof,{"status":"COMPLETE","account_version":account_version,"pre_gap_controls":ATTRIBUTION_CONTROL["pre_gap"],
               "eligible_gap_controls":ATTRIBUTION_CONTROL["eligible_gap"],"all_experiments":len(MATRIX),"native_order_ledger_source":True})


def closed_and_terminal_by_rank(root):
    """Add realized/marked rank diagnostics from the buy-side lot identity."""
    target=root/"diagnostics/r7_realized_and_terminal_by_rank.csv"
    proof=root/"audit/realized_rank_verification.json"
    version=sha256_file(root/"audit/accounts.json")
    if target.is_file() and proof.is_file():
        prior=read(proof)
        if prior["accounts_sha256"]==version and prior["output_sha256"]==sha256_file(target):
            return
    rows=[]
    for stage in STAGES:
        base=raw_states(root,stage)
        ending=[]
        for code in MATRIX:
            path=root/stage/"books"/S0/code
            rank=pd.read_parquet(path/"orders.parquet",columns=SIG+["status","side","selection_rank"])
            rank=rank.loc[rank["side"].eq("buy")&rank["status"].eq("FILLED"),SIG+["selection_rank"]]
            closed=pd.read_parquet(path/"trades.parquet",columns=SIG+["ret"]).rename(columns={"ret":"net_realized"})
            final=pd.read_parquet(path/"terminal.parquet",columns=SIG+["entry_date","quantity","last_close","buy_cost","unrealized_pnl"])
            final=final.merge(rank,on=SIG,validate="one_to_one")
            ending.append(final.assign(experiment=code))
            closed=closed.merge(rank,on=SIG,validate="one_to_one")
            for name,src in (("08_REALIZED",closed),("08_TERMINAL_OPEN",final)):
                d=src.merge(base,on=SIG,validate="one_to_one")
                if name=="08_REALIZED":
                    d["realized_net"]=d["net_realized"]
                for r,sub in d.groupby("selection_rank"):
                    rows.extend({"experiment":code,**r0} for r0 in funnel_scope(sub,stage,name,int(r)))
        pd.concat(ending,ignore_index=True).to_csv(root/stage/"s0_terminal_positions.csv",index=False)
    pd.DataFrame(rows).to_csv(target,index=False)
    write_json(proof,{"status":"COMPLETE","accounts_sha256":version,"output_sha256":sha256_file(target)})
