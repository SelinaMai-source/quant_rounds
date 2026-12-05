"""Pair native cash ledgers, formal family tests and no-risk attribution."""
import numpy as np
import pandas as pd

from core.round27.io import write_json,write_parquet
from core.round28.analysis import _boot_metrics, sample_indices, figures, periods, inference
from core.round30_r7_v1.analysis import (DELTAS, concentration, fee_check, lot_identity, match_lots,
                                        plans_deltas, risk_deltas)
from core.round30_r7_v1.baseline import read
from core.stock_readonly import sha256_file

from .contract import ALPHA,COSTS,E0,FORMAL,FROZEN_GATES as G,MATRIX,NO_RISK,S0,STAGES


def paired(a,b,idx,years):
    outcome=_boot_metrics(a,idx,years)-_boot_metrics(b,idx,years)
    result={"daily_return_observed":float((a-b).mean()),"replications":len(idx),"block":20}
    for i,k in enumerate(("mean","sharpe","cagr","max_dd","ulcer","total_return")):
        q=np.quantile(outcome[:,i],[.025,.975])
        result.update({f"delta_{k}_p025":q[0],f"delta_{k}_p975":q[1]})
    dev=outcome[:,0]-outcome[:,0].mean()
    result["raw_p"]=float((1+(dev>=result["daily_return_observed"]).sum())/(len(idx)+1))
    return result


def holm(p):
    arr=np.asarray(p,dtype=float)
    order=np.argsort(arr,kind="stable")
    out=np.ones(len(arr))
    out[order]=np.minimum(1,np.maximum.accumulate(arr[order]*np.arange(len(arr),0,-1)))
    return out


def pstats(project,at,curve,years,status):
    # Identical E0 columns preserve blocked formal slots in the registered SPA
    # family; a blocked p=1 contributes nothing to testing or promotion.
    frame=curve.copy()
    for x,(factor,_) in FORMAL.items():
        if x not in frame:
            frame[x]=frame[E0]
    _,spa=inference(frame,project,main={E0:None,**FORMAL},baseline=E0,calendar_years=years)
    spa["untested_slots"]={x:status[f] for x,(f,_) in FORMAL.items() if status[f]!="COMPLETE"}
    write_json(at/"spa.json",spa)
    diffs=frame.pct_change().iloc[1:]
    idx=sample_indices(len(diffs))
    raw={}; controls=[]
    for x in curve.columns:
        if x==E0:
            continue
        q=paired(diffs[x].to_numpy(),diffs[E0].to_numpy(),idx,years)
        q["experiment"]=x
        raw[x]=q
        if x.startswith("R31_P2_"):
            ret=x.replace("_P2_","_RET60_",1)
            r=paired(diffs[x].to_numpy(),diffs[ret].to_numpy(),idx,years)
            controls.append({"experiment":x,"comparator":ret,**r})
            q.update({"p_vs_RET60":r["raw_p"]})
    family=[]
    for x,(fid,_) in FORMAL.items():
        if x in raw:
            r=raw[x]
            pv=max(r["raw_p"],r.get("p_vs_RET60",0))
            family.append({**r,"status":"TESTED","p_vs_E0":r["raw_p"],"holm_input":pv})
        else:
            family.append({"experiment":x,"status":status[fid],"holm_input":1.0})
    rows=pd.DataFrame(family)
    rows["holm_p_one_sided"]=holm(rows["holm_input"])
    rows.to_csv(at/"paired_bootstrap.csv",index=False)
    pd.DataFrame(controls).to_csv(at/"fip_vs_ret60_bootstrap.csv",index=False)
    pd.DataFrame(r for x,r in raw.items() if x not in FORMAL).to_csv(at/"diagnostic_bootstrap.csv",index=False)
    return rows.set_index("experiment"),spa,{r["experiment"]:r for r in controls}


def fill_ranks(a,b):
    output={}
    for k in (1,2):
        l,r=(z.loc[z.selection_rank.eq(k)].reset_index().set_index("signal_date").instrument_id for z in (a,b))
        idx=l.index.union(r.index)
        output[f"top{k}_actual_change_days"]=int(l.reindex(idx).fillna("").ne(r.reindex(idx).fillna("")).sum())
    return output


def risk_removed(at,stage,base,other,proof,metrics,root):
    shared=pd.read_parquet(root/"private/strategies"/E0/"daily_risk.parquet").set_index("signal_date")["allocation_multiplier"]
    added=other.loc[other.index.difference(base.index)].reset_index()
    missing=added.signal_date.map(shared).eq(0)
    x=metrics.loc[(S0,NO_RISK)]
    ref=metrics.loc[(S0,E0)]
    return {"stage":stage,"terminal_nav":x.terminal_nav,"total_return":x.total_return,"delta_sharpe":x.sharpe-ref.sharpe,
            "sharpe":x.sharpe,"max_dd":x.max_dd,"closed_trades":x.completed_trades,"buy_fills":x.buy_fills,
            "average_exposure":x.average_exposure,"baseline_exposure":ref.average_exposure,
            "exposure_delta":x.average_exposure-ref.average_exposure,"risk_off_new_fills":int(missing.sum()),
            "risk_off_new_net_pnl_cny":added.loc[missing,"net_pnl"].sum(),
            "risk_off_new_realized_pnl_cny":added.loc[missing&added.state.eq("CLOSED"),"net_pnl"].sum(),**proof}


def stage_analysis(project,root,stage,status):
    at=root/stage
    rows=read(at/"book_index.json")
    allrows=pd.DataFrame([{k:v for k,v in x.items() if k!="books"} for x in rows])
    by=allrows.set_index(["fee","experiment"],verify_integrity=True)
    risks={}
    start,end=STAGES[stage]
    for x in allrows.experiment.unique():
        r=root/"private/strategies"/x/"daily_risk.parquet"
        risks[x]=pd.read_parquet(r).query("signal_date >= @start and signal_date <= @end")
    s0=None
    fees,trades,lot,books,rejections=[],[],[],[],[]
    for fee in COSTS:
        target=at/"books"/fee
        base=lot_identity(target/E0)
        p0=pd.read_parquet(target/E0/"plans.parquet")
        equity={}
        for x in by.xs(fee,level="fee").index:
            b=target/x
            equity[x]=pd.read_parquet(b/"nav.parquet").set_index("trade_date")["total_asset"]
            costs=pd.read_parquet(b/"costs.parquet")
            t=pd.read_parquet(b/"trades.parquet")
            fees.append(fee_check(stage,fee,x,costs,t))
            rejection=pd.read_parquet(b/"rejections.parquet")
            for (event,reason),n in rejection.groupby(["event","reason"],dropna=False).size().items():
                rejections.append({"fee":fee,"experiment":x,"event":event,"reason":reason,"count":n})
            if x!=E0:
                v=lot_identity(b)
                result,details=match_lots(base,v,by.loc[(fee,x),"terminal_nav"]-by.loc[(fee,E0),"terminal_nav"])
                if x==NO_RISK:
                    books.append(risk_removed(at,stage,base,v,result,by,root))
                detail=root/"private/lot_deltas"/stage/fee/f"{x}.parquet"
                write_parquet(detail,details.reset_index())
                lot.append({"fee":fee,"experiment":x,"private_lot_sha256":sha256_file(detail),**result})
                p=pd.read_parquet(b/"plans.parquet")
                trades.append({"fee":fee,"experiment":x,**plans_deltas(p0,p),**fill_ranks(base,v),**risk_deltas(risks[E0],risks[x]),
                               "common_rank_changes":result["common_rank_changes"],"new_fills":result["new_fills"],
                               "deleted_fills":result["deleted_fills"],"target_budget_change_cny":v.target_name_budget.sum()-base.target_name_budget.sum(),
                               "invested_change_cny":v.notional.sum()-base.notional.sum()})
                if fee==S0:
                    public={"signal_date","instrument_id","selection_rank","quantity","target_name_budget","allocation_multiplier","net_pnl","state","net_return",
                            "entry_date","actual_exit_date","entry_reference","exit_reference_price"}
                    cols=[c for c in v.reset_index().columns if c in public]
                    v.reset_index()[cols].assign(experiment=x).to_csv(at/f"s0_trades_{x}.csv",index=False)
            elif fee==S0:
                base.reset_index()[["signal_date","instrument_id","selection_rank","quantity","entry_date","actual_exit_date",
                                    "allocation_multiplier","net_pnl","state","net_return"]].to_csv(at/f"s0_trades_{x}.csv",index=False)
        d=pd.DataFrame(equity)
        if d.isna().any().any():
            raise AssertionError("Daily NAV clocks disagree")
        if fee==S0:
            s0=d
            d.to_csv(at/"daily_nav.csv")
        else:
            d.to_csv(at/f"daily_nav_{fee}.csv")
        if fee==list(COSTS)[-1] and stage.startswith("stage2"):
            pd.testing.assert_frame_equal(d,s0.drop(columns=NO_RISK),check_exact=True)
    month,year=(periods(s0,k) for k in ("M","Y"))
    month.to_csv(at/"monthly_returns.csv")
    year.to_csv(at/"yearly_returns.csv")
    figures(s0,at,main=s0.columns.to_list(),baseline=E0)
    boot,spa,controlled=pstats(project,at,s0,by.loc[(S0,E0),"calendar_years"],status)
    lot=pd.DataFrame(lot)
    lot.to_csv(at/"lot_attribution.csv",index=False)
    traded=pd.DataFrame(trades)
    traded.to_csv(at/"trade_attribution.csv",index=False)
    pd.DataFrame(fees).to_csv(at/"realized_fee_verification.csv",index=False)
    pd.DataFrame(books).to_csv(at/"no_clean_risk.csv",index=False)
    pd.DataFrame(rejections).to_csv(at/"rejection_reasons.csv",index=False)
    for k in DELTAS:
        allrows[f"delta_{k}"]=allrows[k]-allrows.fee.map(by.xs(E0,level="experiment")[k])
    hist=stage.startswith("stage1")
    logm=np.log1p(month).sub(np.log1p(month[E0]),axis=0)
    logy=np.log1p(year).sub(np.log1p(year[E0]),axis=0)
    out,peaks,p2=[],[],[]
    for x in MATRIX:
        if x in (E0,) or x not in s0:
            continue
        a,b=by.loc[(S0,x)],by.loc[(S0,E0)]
        realized=lot.loc[lot.fee.eq(S0)&lot.experiment.eq(x)].iloc[0]
        orders=traded.loc[traded.fee.eq(S0)&traded.experiment.eq(x)].iloc[0]
        aux=orders[["top1_plan_change_days","top2_plan_change_days","top1_actual_change_days","top2_actual_change_days"]].sum()>0
        net={f"wealth_{fee}":by.loc[(fee,x),"terminal_nav"]/by.loc[(fee,E0),"terminal_nav"]-1 for fee in COSTS}
        outside=float(logm.loc[~logm.index.str.startswith(("2024","2025")),x].sum()) if hist else None
        flags={"sharpe_pass":a.sharpe-b.sharpe>G["delta_sharpe_strictly_gt"],"cagr_pass":a.cagr-b.cagr>=G["delta_calendar_cagr_gte"],
               "wealth_pass":net[f"wealth_{S0}"]>=G["relative_terminal_wealth_gte"],
               "drawdown_pass":b.max_dd-a.max_dd<=G["max_drawdown_worsens_lte"],"plan_or_fill_change":bool(aux),
               "fee_persistence":all(v>0 for v in net.values())}
        economic=all(flags.values()) and (not hist or outside>0)
        better_ret=True
        if x.startswith("R31_P2_"):
            alt=x.replace("_P2_","_RET60_",1)
            path={f:by.loc[(f,x),"terminal_nav"]/by.loc[(f,alt),"terminal_nav"]-1 for f in COSTS}
            p2.extend({"experiment":x,"comparator":alt,"cost_scenario":f,"relative_wealth":v} for f,v in path.items())
            better_ret=all(v>0 for v in path.values()) and controlled[x]["delta_mean_p025"]>0
        support=(x in FORMAL and boot.loc[x,"delta_mean_p025"]>0 and boot.loc[x,"holm_p_one_sided"]<=ALPHA
                 and spa["p_values"]["consistent"]<=ALPHA and better_ret)
        out.append({"experiment":x,**flags,**net,"outside_2024_2025_log_wealth":outside,
                    "outside_2024_2025_pass":bool(outside>0) if hist else "NOT_APPLICABLE",
                    "stage_gate":"ECONOMIC_GATE_PASS" if economic and x in FORMAL else "ECONOMIC_GATE_FAIL" if x in FORMAL else "DIAGNOSTIC",
                    "statistical_pass":bool(support)})
        peaks.append(concentration(logm[x],logy[x],stage,x,realized))
    for x,(f,_) in FORMAL.items():
        if x not in s0:
            out.append({"experiment":x,"stage_gate":status[f]})
    gates=pd.DataFrame(out)
    gates.to_csv(at/"economic_gate.csv",index=False)
    pd.DataFrame(p2).to_csv(at/"fip_vs_ret60_costs.csv",index=False)
    pd.DataFrame(peaks).to_csv(at/"concentration.csv",index=False)
    allrows=allrows.merge(gates[["experiment","stage_gate"]],on="experiment",how="left",validate="many_to_one")
    allrows["decision"]=allrows.stage_gate.fillna("BASELINE_OR_DIAGNOSTIC")
    allrows.to_csv(at/"cost_scenarios.csv",index=False)
    allrows.query("fee==@S0").to_csv(at/"summary.csv",index=False)
    write_json(at/"analysis_verification.json",{"book_index":sha256_file(at/"book_index.json"),"status":"COMPLETE"})


def analyze(project,root,status,resume):
    phases={}
    for st in STAGES:
        at=root/st
        proof=at/"analysis_verification.json"
        if not (resume and proof.exists() and read(proof)["book_index"]==sha256_file(at/"book_index.json")):
            stage_analysis(project,root,st,status)
        phases[st]=pd.read_csv(at/"economic_gate.csv").set_index("experiment")
    out=[]
    for x,(f,method) in FORMAL.items():
        if status[f]!="COMPLETE":
            out.append({"experiment":x,"factor":f,"method":method,"status":status[f]})
            continue
        a,b=[d.loc[x] for d in phases.values()]
        gates=[d.stage_gate=="ECONOMIC_GATE_PASS" for d in (a,b)]
        stats=[str(d.statistical_pass).lower()=="true" for d in (a,b)]
        wealth=[d[f"wealth_{S0}"] for d in (a,b)]
        changed=[str(d.plan_or_fill_change).lower()=="true" for d in (a,b)]
        verdict=("CANDIDATE_FOR_FORWARD_VALIDATION" if all(gates) and all(stats) else "NO_EFFECT_ON_SELECTION" if not any(changed)
                 else "LOCAL_OR_UNCERTAIN" if any(v>0 for v in wealth) else "NOT_SUPPORTED")
        out.append({"experiment":x,"factor":f,"method":method,"status":verdict,"hist_wealth":wealth[0],"extension_wealth":wealth[1],
                    "hist_economic":gates[0],"extension_economic":gates[1],"hist_statistical":stats[0],"extension_statistical":stats[1]})
    pd.DataFrame(out).to_csv(root/"factor_decisions.csv",index=False)
    return out
