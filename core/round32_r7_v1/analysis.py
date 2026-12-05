"""Native account metrics, matched trades and the frozen three-slot test."""
import numpy as np
import pandas as pd

from core.round27.io import write_json,write_parquet
from core.round28.analysis import sample_indices,figures,periods,inference
from core.round30_r7_v1.analysis import DELTAS,concentration,fee_check,lot_identity,match_lots,plans_deltas,risk_deltas
from core.round30_r7_v1.baseline import read
from core.round31_r7_v1.analysis import fill_ranks,paired,holm
from core.stock_readonly import sha256_file

from .contract import ALPHA,CONTROLS,COSTS,E0,FORMAL,FROZEN_GATES as G,MATRIX,S0,STAGES


def pstats(project,at,curve,years,status):
    live = [x for x in FORMAL if x in curve]
    if live:
        _,spa = inference(curve,project,main=[E0,*live],baseline=E0,calendar_years=years)
    else:
        spa = {"status":"NO_FORMAL_ALTERNATIVES","alternatives":[]}
    spa["untested"] = {x:status[f] for x,f in FORMAL.items() if x not in live}
    write_json(at/"spa.json",spa)
    diff = curve.pct_change().iloc[1:]
    idx = sample_indices(len(diff))
    base = diff[E0].to_numpy()
    family,controls,diagnostic = [],{},[]
    for code,factor in FORMAL.items():
        if code not in live:
            family.append({"experiment":code,"status":status[factor],"p_vs_e0":1.0,"p_vs_state":1.0,"holm_input":1.0})
            continue
        a = diff[code].to_numpy()
        q = paired(a,base,idx,years)
        c = paired(a,diff[CONTROLS[code]].to_numpy(),idx,years)
        family.append({"experiment":code,"status":"TESTED",**q,"p_vs_e0":q["raw_p"],"p_vs_state":c["raw_p"],
                     "holm_input":max(q["raw_p"],c["raw_p"])})
        controls[code] = c
    for code in curve:
        if code not in (E0,*live):
            diagnostic.append({"experiment":code,"comparator":E0,**paired(diff[code].to_numpy(),base,idx,years)})
    frame = pd.DataFrame(family)
    frame["holm_p_one_sided"] = holm(frame.holm_input)
    frame.to_csv(at/"paired_bootstrap.csv",index=False)
    pd.DataFrame({"experiment":k,"comparator":CONTROLS[k],**v} for k,v in controls.items()).to_csv(at/"vs_state_bootstrap.csv",index=False)
    pd.DataFrame(diagnostic).to_csv(at/"diagnostic_bootstrap.csv",index=False)
    return frame.set_index("experiment"),spa,controls


def actual_sets(a,b):
    one,two = [z.reset_index().groupby("signal_date").instrument_id.agg(frozenset).to_dict() for z in (a,b)]
    return {"actual_top2_set_change_days":sum(one.get(d,frozenset())!=two.get(d,frozenset()) for d in one.keys()|two.keys())}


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
    fees,trades,lot,rejections,contributors=[],[],[],[],[]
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
                detail=root/"private/lot_deltas"/stage/fee/f"{x}.parquet"
                write_parquet(detail,details.reset_index())
                lot.append({"fee":fee,"experiment":x,"private_lot_sha256":sha256_file(detail),**result})
                p=pd.read_parquet(b/"plans.parquet")
                trades.append({"fee":fee,"experiment":x,**plans_deltas(p0,p),**fill_ranks(base,v),**actual_sets(base,v),**risk_deltas(risks[E0],risks[x]),
                               "common_rank_changes":result["common_rank_changes"],"new_fills":result["new_fills"],
                               "deleted_fills":result["deleted_fills"],"target_budget_change_cny":v.target_name_budget.sum()-base.target_name_budget.sum(),
                               "invested_change_cny":v.notional.sum()-base.notional.sum()})
                if fee==S0:
                    sx = v.net_pnl.subtract(base.net_pnl,fill_value=0).rename("net_pnl_delta").reset_index()
                    bystock = sx.groupby("instrument_id").net_pnl_delta.agg(["sum","size"]).sort_values("sum")
                    largest = pd.concat([bystock.head(5),bystock.tail(5)]).reset_index()
                    contributors.extend(largest.assign(experiment=x,scope="stock").to_dict("records"))
                    largest = sx.loc[sx.net_pnl_delta.abs().nlargest(10).index]
                    contributors.extend(largest.rename(columns={"net_pnl_delta":"sum"}).assign(experiment=x,scope="position").to_dict("records"))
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
            pd.testing.assert_frame_equal(d,s0,check_exact=True)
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
    pd.DataFrame(contributors).to_csv(at/"contributors.csv",index=False)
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
        aux = int(orders["actual_top2_set_change_days"])
        net={f"wealth_{fee}":by.loc[(fee,x),"terminal_nav"]/by.loc[(fee,E0),"terminal_nav"]-1 for fee in COSTS}
        outside=float(logm.loc[~logm.index.str.startswith(("2024","2025")),x].sum()) if hist else None
        flags={"sharpe_pass":a.sharpe-b.sharpe>G["delta_sharpe_strictly_gt"],"cagr_pass":a.cagr-b.cagr>=G["delta_calendar_cagr_gte"],
               "wealth_pass":net[f"wealth_{S0}"]>=G["relative_terminal_wealth_gte"],
               "drawdown_pass":b.max_dd-a.max_dd<=G["max_drawdown_worsens_lte"],"actual_fill_change":bool(aux),
               "fee_persistence":all(v>0 for v in net.values())}
        economic=all(flags.values()) and (not hist or outside>0)
        state_wealth = {}
        if x in FORMAL:
            alt = CONTROLS[x]
            state_wealth = {f"vs_state_{f}":by.loc[(f,x),"terminal_nav"]/by.loc[(f,alt),"terminal_nav"]-1 for f in COSTS}
            p2.extend({"experiment":x,"comparator":alt,"cost_scenario":f,"relative_wealth":v}
                      for f,v in zip(COSTS,state_wealth.values(),strict=True))
        support = (x in FORMAL and boot.loc[x,"delta_mean_p025"]>0 and boot.loc[x,"holm_p_one_sided"]<=ALPHA
                   and spa["p_values"]["consistent"]<=ALPHA and controlled[x]["delta_mean_p025"]>0
                   and all(w>0 for w in state_wealth.values()))
        out.append({"experiment":x,**flags,**net,**state_wealth,"actual_top2_set_change_days":aux,"outside_2024_2025_log_wealth":outside,
                    "outside_2024_2025_pass":bool(outside>0) if hist else "NOT_APPLICABLE",
                    "stage_gate":"ECONOMIC_GATE_PASS" if economic and x in FORMAL else "ECONOMIC_GATE_FAIL" if x in FORMAL else "DIAGNOSTIC",
                    "statistical_pass":bool(support)})
        c = concentration(logm[x],logy[x],stage,x,realized)
        c["wealth_ex_best_month"] = np.expm1(logm[x].sum()-logm[x].max())
        c["best_month"] = logm[x].idxmax()
        c["wealth_ex_2024_2025"] = np.expm1(outside) if hist else np.nan
        peaks.append(c)
    for x,f in FORMAL.items():
        if x not in s0:
            out.append({"experiment":x,"stage_gate":status[f]})
    gates=pd.DataFrame(out)
    gates.to_csv(at/"economic_gate.csv",index=False)
    pd.DataFrame(p2).to_csv(at/"vs_state_costs.csv",index=False)
    pd.DataFrame(peaks).to_csv(at/"concentration.csv",index=False)
    allrows=allrows.merge(gates[["experiment","stage_gate"]],on="experiment",how="left",validate="many_to_one")
    allrows["decision"]=allrows.stage_gate.fillna("BASELINE_OR_DIAGNOSTIC")
    allrows.to_csv(at/"cost_scenarios.csv",index=False)
    allrows.query("fee==@S0").to_csv(at/"summary.csv",index=False)
    write_json(at/"analysis_verification.json",{"book_index":sha256_file(at/"book_index.json"),"status":"COMPLETE"})



def analyze(project,root,status):
    phases = []
    for stage in STAGES:
        stage_analysis(project,root,stage,status)
        steps = pd.read_csv(root/stage/"economic_gate.csv").set_index("experiment")
        summary = pd.read_csv(root/stage/"summary.csv").set_index("experiment")
        phases.append((steps,summary))
    result = []
    for code,f in FORMAL.items():
        row = {"experiment":code,"factor":f,"auto_promote":False}
        if status[f]!="COMPLETE":
            result.append({**row,"status":status[f]})
            continue
        g = [x.loc[code] for x,_ in phases]
        w = [r[f"wealth_{S0}"] for r in g]
        vs = [r[f"vs_state_{S0}"] for r in g]
        actual = [int(r.actual_top2_set_change_days) for r in g]
        economic = [r.stage_gate=="ECONOMIC_GATE_PASS" for r in g]
        supported = [bool(r.statistical_pass) for r in g]
        label = ("CANDIDATE_FOR_FORWARD" if all(economic) and all(supported) else
                 "INSUFFICIENT_EVIDENCE" if min(actual)<5 else
                 "LOCAL_IMPROVEMENT" if any(v>0 for v in w) else "NOT_SUPPORTED")
        for tag,piece,wealth,state,count,econ,test in zip(("hist","extension"),phases,w,vs,actual,economic,supported,strict=True):
            x,_ = piece
            v = x.loc[code]
            row.update({f"{tag}_wealth_vs_e0":wealth,f"{tag}_wealth_vs_state":state,
                        f"{tag}_changed_fill_days":count,f"{tag}_econ_pass":econ,f"{tag}_test_pass":test})
        result.append({**row,"status":label})
    out = pd.DataFrame(result)
    out.to_csv(root/"factor_decisions.csv",index=False)
    return out
