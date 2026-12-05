"""Coverage, sparse information and actual selection diagnostics from the locked panels."""
import numpy as np
import pandas as pd

from core.round30_r7_v1.analysis import lot_identity
from core.round30_r7_v1.baseline import KEYS,SIG,fit_panel,read
from core.round30_r7_v1.diagnostics import rank_ic,within_day
from core.round31_r7_v1.diagnostics import layers
from core.round7.contract import TEN_HEAD

from .contract import E0,FIELDS,FORMAL,MATRIX,S0,STAGES

KEY_ALIAS = {"signal_date":"trade_date"}


def coverage(frame,field):
    valid = frame[field].notna()
    results = {"rows":len(frame),"valid":int(valid.sum()),"nonzero":int((valid&frame[field].ne(0)).sum()),
               "available_fraction":valid.mean(),"effective_days":frame.loc[valid,"trade_date"].nunique(),
               "effective_instruments":frame.loc[valid,"instrument_id"].nunique()}
    if "issuer_id" in frame:
        results["issuer_count"] = frame.loc[valid,"issuer_id"].nunique()
    return results


def ic_daily(part,x,y,controls):
    rows = []
    for date,d in part.groupby("trade_date",sort=True):
        z = d[[x,y,*controls]].to_numpy(dtype=float,na_value=np.nan)
        both = np.isfinite(z[:,:2]).all(axis=1)
        raw = rank_ic(z[both,:2])
        common,conditional,n = within_day(z,len(controls))
        rows.append({"date":date,"raw_ic":raw,"common_ic":common,"conditional_ic":conditional,"pairs":int(both.sum()),
                     "common_pairs":n,"target_observed":int(d[y].notna().sum())})
    return pd.DataFrame(rows)


def period_ic(rows):
    if rows.empty:
        return
    for kind,fmt in [("phase",None),("year","%Y"),("month","%Y-%m")]:
        g = rows.groupby(rows.date.dt.strftime(fmt) if fmt else rows.date.map(lambda _:"ALL"))
        for period,d in g:
            yield {"grain":kind,"period":period,"days":len(d),"pairs":d.pairs.sum(),"common_pairs":d.common_pairs.sum(),
                    "target_observed":d.target_observed.sum(),
                    **{k:d[k].mean() for k in ("raw_ic","common_ic","conditional_ic")},
                    **{k+"_days":int(d[k].count()) for k in ("raw_ic","common_ic","conditional_ic")}}


def evidence(project,root,status):
    orig = project/"result/round30_r7_v1/factors/factor_panel.parquet"
    h = TEN_HEAD
    train = pd.read_parquet(root/"data/ten_train.parquet")
    c = pd.read_parquet(root/"data/ten_candidates.parquet",columns=KEYS+[h.target,h.label_end_column,"g1_ret_5","g0_amt_vs_5","g3_days_since_limit"])
    prior = pd.read_parquet(orig,columns=KEYS+["r29_apl_beta60","r29_pre_turnover_cv20"])
    c = c.merge(prior,on=KEYS,how="left",validate="one_to_one")
    scores = pd.read_parquet(root/"private/scopes/ten_base.parquet").rename(columns={**KEY_ALIAS,"score":"original_ten"})
    fused = pd.read_parquet(root/"private/strategies"/E0/"pre_risk_fused.parquet").rename(columns={**KEY_ALIAS,"score":"original_fused"})
    c = c.merge(scores,on=KEYS,how="left",validate="one_to_one").merge(fused,on=KEYS,how="left",validate="one_to_one")
    results,cover,surface,redundancy,tails,status_counts = [],[],[],[],[],[]
    actual_tail = []
    event_rows = []
    raw_suspension = []
    if status["P1"]=="COMPLETE":
        from .bonds import ymd
        for path in sorted((root/"cache/bonds").glob("suspend_*.parquet")):
            m = pd.read_parquet(path)
            if {"MARKET_CODE","SUSPEND_DATE","SUSPEND_REASON"}<=set(m):
                raw_suspension.append(m[["MARKET_CODE","SUSPEND_DATE","SUSPEND_REASON"]])
        events = pd.concat(raw_suspension,ignore_index=True).drop_duplicates()
        events["SUSPEND_DATE"] = ymd(events.SUSPEND_DATE)
        events = dict(tuple(events.groupby("MARKET_CODE")))
    formatted = {}
    for f in ("P1","P2","P3"):
        frame = pd.read_parquet(root/"factors"/f"{f}.parquet")
        x = FIELDS[f]
        formatted[f] = frame
        for year,g in frame.groupby(frame.trade_date.dt.year):
            cover.append({"factor":f,"year":year,"sample":"original_key_union",**coverage(g,x)})
            status_counts.extend({"factor":f,"year":year,"state":k,"count":int(v)} for k,v in g.status.value_counts().items())
        for year in range(2018,2027):
            ffit = fit_panel(h,train,year)[KEYS].merge(frame,on=KEYS,how="left")
            cover.append({"factor":f,"year":year,"sample":"training_window",**coverage(ffit,x)})
        for stage,(start,end) in STAGES.items():
            p = c.query("trade_date>=@start and trade_date<=@end").merge(frame,on=KEYS,how="left",validate="one_to_one")
            target = h.target
            mature = p[h.label_end_column].le(pd.Timestamp(end))
            p[target] = p[target].where(mature)
            for pool,s in {"original_candidate":p,"scored":p.loc[p.original_ten.notna()],
                           "gap":p.loc[p.original_fused.notna()]}.items():
                for year,g in s.groupby(s.trade_date.dt.year):
                    cover.append({"factor":f,"year":year,"sample":pool,**coverage(g,x)})
                surface.append({"stage":stage,"factor":f,"experiment":E0,"pool":pool,"month":"ALL",**coverage(s,x)})
                for month,z in s.groupby(s.trade_date.dt.strftime("%Y-%m")):
                    surface.append({"stage":stage,"factor":f,"experiment":E0,"pool":pool,"month":month,**coverage(z,x)})
                if status[f]!="COMPLETE":
                    continue
                near = ["g1_ret_5","g0_amt_vs_5","g3_days_since_limit"]
                if f=="P3":
                    near += ["log_adv20","prior_limit_count120","r29_apl_beta60","r29_pre_turnover_cv20"]
                if pool=="original_candidate":
                    ctrl = ["original_ten",*near]
                else:
                    ctrl = ["original_ten",*near] + (["original_fused"] if pool=="gap" else [])
                targets={target:"mature_d1_buy_to_original_exit"}
                if f=="P1":
                    targets["close_to_open"]="D_close_to_D1_open"
                    s = s.copy()
                    s.loc[s.trade_date.ge(pd.Timestamp(end)),"close_to_open"] = np.nan
                for y,display in targets.items():
                    info = ic_daily(s,x,y,ctrl)
                    results.extend({"stage":stage,"factor":f,"pool":pool,"target":display,
                                    "controls":"+".join(ctrl),**r} for r in period_ic(info))
                    pair = s[[x,y]].dropna()
                    if len(pair):
                        for q in (.05,.5,.95):
                            fq = pair[x].quantile(q)
                            tails.append({"stage":stage,"factor":f,"pool":pool,"target":display,"q":q,"factor_at_q":fq,
                                "lower_mean":pair.loc[pair[x].le(fq),y].mean(),"upper_mean":pair.loc[pair[x].ge(fq),y].mean()})
                for z in near:
                    columns = s[[x,z]].dropna()
                    redundancy.append({"stage":stage,"factor":f,"pool":pool,"nearby":z,"common_rows":len(columns),
                                       "rank_correlation":rank_ic(columns.to_numpy())})
            for code,(ff,mode) in MATRIX.items():
                if code!=E0 and ff!=f:
                    continue
                if not (root/stage/"books"/S0/code/"summary.json").is_file():
                    continue
                for pool,selected in layers(root,stage,code).items():
                    s = selected.rename(columns=KEY_ALIAS).merge(frame,on=KEYS,how="left",validate="many_to_one")
                    for rank,by_rank in [("ALL",s),*s.groupby("selection_rank")]:
                        for month,g in [("ALL",by_rank),*by_rank.groupby(by_rank.trade_date.dt.strftime("%Y-%m"))]:
                            surface.append({"stage":stage,"factor":f,"experiment":code,"pool":pool,"month":month,"rank":rank,**coverage(g,x)})
                    if f=="P1" and pool=="ACTUALLY_FILLED":
                        subset = s.loc[s[x].notna()].copy()
                        lots = lot_identity(root/stage/"books"/S0/code).reset_index().rename(columns=KEY_ALIAS)
                        merged = lots.merge(subset[KEYS+[x,"close_to_open","selected_bond"]],on=KEYS,how="inner",validate="one_to_one")
                        for q in (.05,.95):
                            if not len(merged):
                                continue
                            value = merged[x].quantile(q)
                            select = merged.loc[merged[x].le(value) if q==.05 else merged[x].ge(value)]
                            closed = select.loc[select.state.eq("CLOSED"),"net_return"]
                            actual_tail.append({"stage":stage,"experiment":code,"quantile":q,
                                 "positions":len(select),"closed_positions":len(closed),"mean_close_to_open":select.close_to_open.mean(),
                                 "actual_closed_net_mean":closed.mean(),"actual_closed_win_rate":closed.gt(0).mean()})
                        for row in merged.itertuples(index=False):
                            record = events.get(row.selected_bond)
                            if record is None:
                                continue
                            relevant = record.loc[record.SUSPEND_DATE.between(row.trade_date-pd.Timedelta(days=7),row.trade_date)]
                            for event in relevant.itertuples(index=False):
                                event_rows.append({"stage":stage,"experiment":code,"stock":row.instrument_id,"bond":row.selected_bond,
                                    "signal_date":row.trade_date,"suspension_date":event.SUSPEND_DATE,
                                    "category":"redemption_or_delisting" if any(x in str(event.SUSPEND_REASON) for x in ("赎回","摘牌")) else "other_suspend_reason"})
                        counts = subset.groupby("selected_bond").agg(fills=("instrument_id","size"),
                            first=("trade_date","min"),last=("trade_date","max")).reset_index()
                        if len(counts):
                            counts.to_csv(root/"diagnostics"/f"bond_trade_overlap_{stage}_{code}.csv",index=False)
    for name,tables in {"coverage_by_year":cover,"factor_information":results,"selection_and_fill_coverage":surface,
                       "factor_state_counts":status_counts,"redundancy":redundancy,"factor_tails":tails}.items():
        pd.DataFrame(tables).to_csv(root/"factors"/f"{name}.csv",index=False)
    pd.DataFrame(actual_tail,columns=["stage","experiment","quantile","positions","closed_positions","mean_close_to_open",
        "actual_closed_net_mean","actual_closed_win_rate"]).to_csv(root/"diagnostics/cb_actual_tail.csv",index=False)
    pd.DataFrame(event_rows,columns=["stage","experiment","stock","bond","signal_date","suspension_date","category"]).to_csv(
        root/"diagnostics/cb_earlier_suspension_overlap.csv",index=False)
    # Attribute the largest post-cost wealth changes to actual traded symbols, and
    # expose available bond observations on those exact signal keys.
    for st in STAGES:
        out = pd.read_csv(root/st/"contributors.csv",parse_dates=["signal_date"])
        for code,f in FORMAL.items():
            if status[f]!="COMPLETE":
                continue
            z = out.loc[out.experiment.eq(code)&out.scope.eq("position")].rename(columns=KEY_ALIAS)
            fields = [FIELDS[f],"status"]+(["selected_bond"] if f=="P1" else [])
            z.merge(formatted[f][KEYS+fields],on=KEYS,how="left").to_csv(
                root/"diagnostics"/f"contribution_factors_{st}_{code}.csv",index=False)
