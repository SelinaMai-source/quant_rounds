"""Ledger-based N3 date restoration and separate account comparisons for risk."""
import numpy as np
import pandas as pd

from core.round27.io import write_json
from core.round28.analysis import _changed,periods
from core.round30_r7_v1.analysis import lot_identity,match_lots,plans_deltas,risk_deltas
from core.round30_r7_v1.baseline import SIG,order,read
from core.round31_r7_v1.analysis import fill_ranks

from .accounts import STAGE2,ref_signal_identity
from .contract import BINARY,E0,HALF,N3,N3_DAYS,NO_RISK,RESTORE,RESTORE_DAYS,S0,STAGES

RISK_CODES=(E0,NO_RISK,HALF,BINARY)


def book(root,stage,code,fee=S0):
    return root/stage/"books"/fee/code


def plan_ids(base,other,rank):
    views = [d.loc[d.selection_rank.eq(rank)].set_index("signal_date").instrument_id for d in (base,other)]
    i = views[0].index.union(views[1].index)
    a,b = (x.reindex(i).fillna("") for x in views)
    return i[a.ne(b)]


def full_ranks(frame,stage):
    start,end=STAGES[stage]
    frame=order(frame.loc[frame.signal_date.between(start,end)]).groupby("signal_date").head(2)
    return frame.assign(selection_rank=frame.groupby("signal_date").cumcount()+1)


def signal_dir(project,root,code):
    local=root/"private/strategies"/code
    return local if local.is_dir() else ref_signal_identity(project,code)["path"]


def n3_attribution(project,root):
    s=STAGE2
    a,b,c=(book(root,s,x) for x in (E0,N3,RESTORE))
    base,better,counter=map(lot_identity,(a,b,c))
    pa,pb=(pd.read_parquet(x/"plans.parquet") for x in (a,b))
    sa,sb=(signal_dir(project,root,x) for x in (E0,N3))
    ra,rb=(pd.read_parquet(x/"daily_risk.parquet") for x in (sa,sb))
    start,end=STAGES[s]
    ra,rb=(x.loc[x.signal_date.between(start,end)] for x in (ra,rb))
    rsk=risk_deltas(ra,rb)
    ranked=[full_ranks(pd.read_parquet(x/"pre_risk_fused.parquet"),s) for x in (sa,sb)]
    selected=set(pd.to_datetime(N3_DAYS))
    observed=set(plan_ids(pa,pb,2))
    cmp={"top1_plan_change_days":len(plan_ids(pa,pb,1)),"top2_plan_changed_signals":sorted(str(x.date()) for x in observed),
         "four_dates_match":observed==selected,"pre_risk_top1_change_days":len(plan_ids(*ranked,1)),
         "pre_risk_top2_change_days":len(plan_ids(*ranked,2)),**rsk}
    passive=plan_ids(*ranked,2).difference(pd.DatetimeIndex(sorted(observed)))
    cmp["pre_risk_extra_top2_dates"]=[str(x.date()) for x in passive]
    state=ra.set_index("signal_date").allocation_multiplier
    cmp["pre_risk_extra_top2_e0_multiplier"]=[float(state.loc[x]) for x in passive]
    cmp.update(fill_ranks(base,better))
    change=sorted(selected|observed)
    o1,o2=(pd.read_parquet(x/"orders.parquet").query("side=='buy' and selection_rank==2").set_index("signal_date") for x in (a,b))
    unique_new=better.loc[better.index.difference(base.index)].reset_index()
    unique_deleted=base.loc[base.index.difference(better.index)].reset_index()
    rows=[]
    for day in change:
        r={"signal_date":day,"requested_date":day in selected}
        for col,orders,lots in (("e0",o1,unique_deleted),("n3",o2,unique_new)):
            order_rec=orders.loc[day] if day in orders.index else pd.Series(dtype=object)
            for field in ("instrument_id","status","reason","notional","quantity","open_gap","target_name_budget"):
                r[f"{col}_{field}"]=order_rec.get(field)
            chosen=lots.loc[lots.signal_date.eq(day),"net_pnl"]
            r[f"{col}_exclusive_net_pnl"]=chosen.sum()
        r["exclusive_trade_wealth_delta"]=r["n3_exclusive_net_pnl"]-r["e0_exclusive_net_pnl"]
        rows.append(r)
    table=pd.DataFrame(rows)
    table.to_csv(root/"diagnostics/n3_four_dates.csv",index=False)
    base_end,n3_end,new_end=[read(x/"summary.json")["terminal_nav"] for x in (a,b,c)]
    original,_=match_lots(base,better,n3_end-base_end)
    restored,_=match_lots(counter,better,n3_end-new_end)
    net=table.exclusive_trade_wealth_delta.sum()
    pd.testing.assert_series_equal(ra.set_index("signal_date").allocation_multiplier,
                                   rb.set_index("signal_date").allocation_multiplier,check_exact=True)
    original = {k:(None if pd.isna(v) else float(v) if isinstance(v,np.generic) else v) for k,v in original.items()}
    restored = {k:(None if pd.isna(v) else float(v) if isinstance(v,np.generic) else v) for k,v in restored.items()}
    write_json(root/"diagnostics/n3_attribution.json",{
        "status":"COMPLETE","scope":"2026 S0; attribution uses original archived N3 prediction",
        "rank_and_risk":cmp,"base_end":base_end,"n3_end":n3_end,"actual_restore_end":new_end,
        "n3_delta":n3_end-base_end,"restore_delta_vs_e0":new_end-base_end,"n3_minus_restore_native":n3_end-new_end,
        "exclusive_four_date_net":float(net),"common_quantity_cash_terminal_residual":float(n3_end-base_end-net),
        "pairwise_lot_reconciliation":original,"original_vs_restore_account_path_reconciliation":restored,
        "restored_dates":RESTORE_DAYS,"qualification":"POST_HOC_ATTRIBUTION_ONLY"})


def selection_deltas(root,project,stage,code,fee):
    a,b=(book(root,stage,x,fee) for x in (E0,code))
    L,R=map(lot_identity,(a,b))
    p,q=(pd.read_parquet(x/"plans.parquet") for x in (a,b))
    old,new=(pd.read_parquet(x/"orders.parquet").query("side=='buy'") for x in (a,b))
    s0,s1=(signal_dir(project,root,x) for x in (E0,code))
    start,end=STAGES[stage]
    risk0,risk1=(d.loc[d.signal_date.between(start,end)] for d in (pd.read_parquet(x/"daily_risk.parquet") for x in (s0,s1)))
    count=fill_ranks(L,R)
    actual=set()
    planned=set()
    rej=set()
    for rank in (1,2):
        actual.update(plan_ids(L.reset_index(),R.reset_index(),rank))
        planned.update(plan_ids(p,q,rank))
        z=[]
        for orders in (old,new):
            y=orders.loc[orders.selection_rank.eq(rank)&orders.status.eq("REJECTED")].set_index("signal_date")
            z.append(y.instrument_id.astype(str)+"/"+y.reason.fillna("").astype(str))
        idx=z[0].index.union(z[1].index)
        rej.update(idx[z[0].reindex(idx).fillna("").ne(z[1].reindex(idx).fillna(""))])
    lr=L.index.intersection(R.index)
    qq=L.loc[lr].quantity.ne(R.loc[lr].quantity)
    qa=set(lr[qq].get_level_values(0))
    rcc=risk0.set_index("signal_date").allocation_multiplier
    rdd=risk1.set_index("signal_date").allocation_multiplier
    ridx=rcc.index.union(rdd.index)
    change=set(ridx[rcc.reindex(ridx).fillna(0).ne(rdd.reindex(ridx).fillna(0))])
    nav_delta=read(b/"summary.json")["terminal_nav"]-read(a/"summary.json")["terminal_nav"]
    attribution,details=match_lots(L,R,nav_delta)
    added=R.loc[R.index.difference(L.index)].reset_index()
    removed=L.loc[L.index.difference(R.index)].reset_index()
    replace=set(added.signal_date)&set(removed.signal_date)
    changed_net=added.net_pnl.sum()-removed.net_pnl.sum()
    real=added.loc[added.signal_date.isin(replace),"net_pnl"].sum()-removed.loc[removed.signal_date.isin(replace),"net_pnl"].sum()
    rejected_or_fewer=removed.loc[removed.signal_date.isin(rej-set(replace)),"net_pnl"].sum()
    metrics = {"actual_any_changed_days":len(actual),"pure_plan_change_days":len(planned-actual),
        "reject_change_days":len(rej),"stock_shares_only_days":len(qa-actual-planned-rej-change),
        "risk_only_days":len(change-actual-planned-rej-qa),"both_side_replacement_days":len(replace),
        "both_side_replacement_net_cny":real,"exclusive_signal_slot_net_cny":changed_net,
        "removed_pnl_on_rejection_change_days_without_two_sided_swap":-rejected_or_fewer,**count,
        **plans_deltas(p,q),**risk_deltas(risk0,risk1),**attribution}
    if fee==S0:
        x=R.reset_index().merge(L.reset_index()[SIG+["net_pnl","quantity"]],on=SIG,how="outer",suffixes=("_candidate","_e0"))
        x["delta"]=x.net_pnl_candidate.fillna(0)-x.net_pnl_e0.fillna(0)
        by_stock=x.groupby("instrument_id").delta.agg(["sum","count"])
        by_stock.loc[by_stock["sum"].abs().nlargest(20).index].to_csv(root/stage/f"stock_contribution_{code}.csv")
    return metrics


def risk_accounts(project,root):
    summary,contributions,groups,tail,month_impacts=[],[],[],[],[]
    for stage in STAGES:
        start,end=STAGES[stage]
        risk=pd.read_parquet(signal_dir(project,root,E0)/"daily_risk.parquet").set_index("signal_date").allocation_multiplier
        curves={}
        for x in RISK_CODES:
            path=book(root,stage,x)
            row=read(path/"summary.json")
            summary.append({"stage":stage,**{k:v for k,v in row.items() if k!="books"}})
            nav=pd.read_parquet(path/"nav.parquet").set_index("trade_date")
            curves[x]=nav.total_asset
            lots=lot_identity(path).reset_index()
            lots["original_multiplier"]=lots.signal_date.map(risk)
            xex=(nav.market_value/nav.total_asset).rename("exposure")
            group={"original_multiplier":lots.original_multiplier,"year":lots.signal_date.dt.year,"month":lots.signal_date.dt.strftime("%Y-%m")}
            for name,pieces in group.items():
                for tag,t in lots.groupby(pieces):
                    dd={"stage":stage,"experiment":x,"group":name,"value":str(tag),"buy_fills":len(t),
                        "closed":int(t.state.eq("CLOSED").sum()),"net_cny":t.net_pnl.sum(),"invested_cny":t.notional.sum(),
                        "mean_allocation":t.allocation_multiplier.mean(),"mean_net_return":t.net_return.mean(),
                        "p05_net_return":t.net_return.quantile(.05),"max_win_cny":t.net_pnl.max(),"max_loss_cny":t.net_pnl.min()}
                    idx=xex.index
                    if name=="original_multiplier":
                        ex=xex.loc[idx.map(risk)==tag]
                    elif name=="year":
                        ex=xex.loc[idx.year==tag]
                    else:
                        ex=xex.loc[idx.strftime("%Y-%m")==tag]
                    groups.append({**dd,"average_daily_exposure":ex.mean()})
            total=nav.total_asset.iloc[-1]-300_000
            largest=lots.loc[lots.net_pnl.idxmax()]
            months=lots.groupby(lots.signal_date.dt.strftime("%Y-%m")).net_pnl.sum()
            tail.append({"stage":stage,"experiment":x,"largest_winner":largest.instrument_id,
                         "largest_winner_signal":largest.signal_date,"largest_winner_net_cny":largest.net_pnl,
                         "terminal_wealth_delta_after_static_exclusion":total-largest.net_pnl,"terminal_wealth_delta_all":total,
                         "signal_lot_pnl_june":months.get("2026-06",np.nan),"signal_lot_pnl_october":months.get("2026-10",np.nan),
                         "note":"Static arithmetic on realized-plus-marked lot contributions, not an alternative execution"})
        monthly=periods(pd.DataFrame(curves),"M")
        yearly=periods(pd.DataFrame(curves),"Y")
        stage_root=root/stage
        monthly.to_csv(stage_root/"risk_diagnostic_monthly.csv")
        yearly.to_csv(stage_root/"risk_diagnostic_yearly.csv")
        paired=[(NO_RISK,BINARY,"participation_dates"),(BINARY,E0,"scaling_on_active_dates"),
                (NO_RISK,HALF,"budget_at_always_active")]
        for test,ref,why in paired:
            n0,n1=(curves[x].iloc[-1] for x in (ref,test))
            r0,r1=(lot_identity(book(root,stage,x)) for x in (ref,test))
            m,d=match_lots(r0,r1,n1-n0)
            contributions.append({"stage":stage,"test":test,"reference":ref,"purpose":why,"relative_end_wealth":n1/n0-1,**m})
            logdiff=np.log1p(monthly[test])-np.log1p(monthly[ref])
            amt=lambda p:float(np.expm1(logdiff.drop(index=p,errors="ignore").sum()))
            month_impacts.append({"stage":stage,"test":test,"reference":ref,"best_month":logdiff.idxmax(),
                "exclude_june_contribution":amt(["2026-06"]) if stage==STAGE2 else np.nan,
                "exclude_october_contribution":amt(["2026-10"]) if stage==STAGE2 else np.nan,
                "exclude_both_contribution":amt(["2026-06","2026-10"]) if stage==STAGE2 else np.nan,
                "exclude_best_month_contribution":amt([logdiff.idxmax()]),"type":"STATIC_LOG_WEALTH_CONTRIBUTION"})
    for filename,frame in (("risk_diagnostic_summary",summary),("risk_policy_comparisons",contributions),
                           ("risk_trade_groups",groups),("risk_tail_concentration",tail),("risk_month_concentration",month_impacts)):
        pd.DataFrame(frame).to_csv(root/"diagnostics"/f"{filename}.csv",index=False)
