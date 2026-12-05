"""Frozen two-phase decision, original-engine audit and paired bootstrap."""
import numpy as np
import pandas as pd

from core.round27.io import write_json
from core.round28.analysis import figures,inference,periods,sample_indices
from core.round30_r7_v1.analysis import DELTAS,concentration,fee_check
from core.round30_r7_v1.baseline import read
from core.round31_r7_v1.analysis import holm,paired

from .contract import ALPHA,COSTS,E0,FORMAL,FROZEN_GATES as G,MAIN_REFS,MATRIX,S0,STAGES
from .diagnostics import book,selection_deltas,signal_dir

SEGMENTS={"2018–2021 (risk development included)":("2018-01-01","2021-12-31"),
          "2022–2023":("2022-01-01","2023-12-31"),"2024–2025":("2024-01-01","2025-12-31"),
          "2026 H1":("2026-01-01","2026-06-30"),"2026 H2 through 11-30":("2026-07-01","2026-11-30")}


def statistic(curve,years,project,stage,status):
    running=[x for x in FORMAL if x in curve]
    values=curve.pct_change().iloc[1:]
    indices=sample_indices(len(values))
    base=values[E0].to_numpy()
    if running:
        _, spa=inference(curve,project,main=[E0,*running],baseline=E0,calendar_years=years)
    else:
        spa={"status":"NO_LIVE_HYPOTHESES","alternatives":[]}
    spa["blocked_slots"]={x:status[f] for x,(f,_) in FORMAL.items() if x not in running}
    write_json(stage/"spa.json",spa)
    rows=[]
    for x,(f,_) in FORMAL.items():
        r=paired(values[x].to_numpy(),base,indices,years) if x in running else {"raw_p":1.0}
        rows.append({"experiment":x,"status":"TESTED" if x in running else status[f],**r})
    tables=pd.DataFrame(rows)
    tables["holm_p_one_sided"]=holm(tables.raw_p)
    tables.to_csv(stage/"paired_bootstrap.csv",index=False)
    return tables.set_index("experiment"),spa


def stage_analysis(project,root,stage,status):
    at=root/stage
    rows=read(at/"book_index.json")
    plain=pd.DataFrame([{k:v for k,v in row.items() if k!="books"} for row in rows])
    by=plain.set_index(["fee","experiment"],verify_integrity=True)
    base=by.xs(E0,level="experiment")
    for c in DELTAS:
        plain[f"delta_{c}"]=plain[c]-plain.fee.map(base[c])
    plain["relative_wealth"]=plain.terminal_nav/plain.fee.map(base.terminal_nav)-1
    plain.to_csv(at/"cost_scenarios.csv",index=False)
    plain.query("fee==@S0").to_csv(at/"summary.csv",index=False)
    rejects,all_fees,attr=[],[],[]
    curves={}
    for fee in COSTS:
        cases={}
        for x in by.xs(fee,level="fee").index:
            path=book(root,stage,x,fee)
            nav=pd.read_parquet(path/"nav.parquet").set_index("trade_date")
            cases[x]=nav.total_asset
            all_fees.append(fee_check(stage,fee,x,pd.read_parquet(path/"costs.parquet"),pd.read_parquet(path/"trades.parquet")))
            rez=pd.read_parquet(path/"rejections.parquet")
            for (event,reason),n in rez.groupby(["event","reason"],dropna=False).size().items():
                rejects.append({"fee":fee,"experiment":x,"event":event,"reason":reason,"count":n})
            if x!=E0:
                attr.append({"experiment":x,"fee":fee,**selection_deltas(root,project,stage,x,fee)})
            if fee==S0:
                for name,cols in {
                    "orders":["signal_date","execution_date","instrument_id","side","selection_rank","status","reason","quantity","notional","allocation_multiplier","target_name_budget"],
                    "trades":["signal_date","entry_date","actual_exit_date","instrument_id","entry_price","exit_price","initial_quantity","exit_quantity","net_pnl","ret","stamp_tax"],
                    "terminal":["trade_date","signal_date","instrument_id","quantity","market_value","unrealized_pnl"],
                    "nav":["trade_date","cash","market_value","total_asset","initial_valuation"],
                }.items():
                    pd.read_parquet(path/f"{name}.parquet",columns=cols).to_csv(at/f"s0_{name}_{x}.csv",index=False)
                risk=pd.read_parquet(signal_dir(project,root,x)/"daily_risk.parquet")
                start,end=STAGES[stage]
                risk.loc[risk.signal_date.between(start,end),["signal_date","allocation_multiplier"]].to_csv(at/f"s0_risk_{x}.csv",index=False)
        curves[fee]=pd.DataFrame(cases)
        if curves[fee].isna().any().any():
            raise AssertionError("Native accounts did not share phase sessions")
        curves[fee].to_csv(at/("daily_nav.csv" if fee==S0 else f"daily_nav_{fee}.csv"))
    if stage==list(STAGES)[1]:
        other=curves[list(COSTS)[-1]]
        pd.testing.assert_frame_equal(curves[S0][other.columns],other,check_exact=True)
    curves=curves[S0]
    ym={k:periods(curves,k) for k in ("M","Y")}
    for p,q in (("monthly_returns","M"),("yearly_returns","Y")):
        ym[q].to_csv(at/f"{p}.csv")
    figures(curves,at,main=[x for x in curves if x in MATRIX],baseline=E0)
    changes=pd.DataFrame(attr)
    changes.to_csv(at/"trade_attribution.csv",index=False)
    pd.DataFrame(all_fees).to_csv(at/"realized_fee_verification.csv",index=False)
    pd.DataFrame(rejects).to_csv(at/"rejection_reasons.csv",index=False)
    current=by.xs(S0,level="fee")
    boot,spa=statistic(curves,current.loc[E0,"calendar_years"],project,at,status)
    hist=stage.startswith("stage1")
    monthly,yearly=(np.log1p(ym[k]).sub(np.log1p(ym[k][E0]),axis=0) for k in ("M","Y"))
    gates,conc,segments=[],[],[]
    for x in curves:
        for period,(start,end) in SEGMENTS.items():
            real=curves[x].loc[curves.index.to_series().between(start,end)]
            if len(real)<=1:
                continue
            before=curves[x].loc[curves.index.to_series().lt(real.index[0])]
            initial=before.iloc[-1] if len(before) else 300_000
            value=real.iloc[-1]/initial-1
            ref=curves[E0].loc[real.index[-1]]/(curves[E0].loc[before.index[-1]] if len(before) else 300_000)-1
            segments.append({"experiment":x,"segment":period,"period_return":value,"E0_return":ref,
                             "relative_wealth":(1+value)/(1+ref)-1})
    pd.DataFrame(segments).to_csv(at/"fixed_segments.csv",index=False)
    for x,(f,mode) in FORMAL.items():
        if x not in curves:
            gates.append({"experiment":x,"factor":f,"mode":mode,"gate":status[f]})
            continue
        ref,obs=current.loc[E0],current.loc[x]
        gains={fee:by.loc[(fee,x),"terminal_nav"]/base.loc[fee,"terminal_nav"]-1 for fee in COSTS}
        outside=float(monthly.loc[~monthly.index.str.startswith(("2024","2025")),x].sum())
        c=changes.loc[changes.fee.eq(S0)&changes.experiment.eq(x)].iloc[0]
        flags={"sharpe_pass":obs.sharpe-ref.sharpe>G["delta_sharpe_strictly_gt"],
             "cagr_pass":obs.cagr-ref.cagr>=G["delta_calendar_cagr_gte"],
             "wealth_pass":gains[S0]>=G["relative_terminal_wealth_gte"],
             "drawdown_pass":ref.max_dd-obs.max_dd<=G["max_drawdown_worsens_lte"],
             "actual_trade_pass":c.actual_any_changed_days>0,"all_fees_pass":all(q>0 for q in gains.values()),
             "exclude_2024_2025_pass":outside>0 if hist else True}
        economic=all(flags.values())
        evidence=boot.loc[x,"holm_p_one_sided"]<=ALPHA and spa["p_values"]["consistent"]<=ALPHA and boot.loc[x,"delta_mean_p025"]>0
        gates.append({"experiment":x,"factor":f,"mode":mode,"gate":"PASS" if economic else "FAIL","statistical_support":bool(evidence),
             **flags,"delta_sharpe":obs.sharpe-ref.sharpe,"delta_calendar_cagr":obs.cagr-ref.cagr,
             "delta_cumulative":obs.total_return-ref.total_return,"outside_2024_2025_log_wealth":outside if hist else np.nan,
             "outside_applicable":hist,"actual_any_changed_days":c.actual_any_changed_days,**{f"wealth_{fee}":v for fee,v in gains.items()}})
        best=monthly[x].idxmax()
        conc.append({**concentration(monthly[x],yearly[x],stage,x,c),
                     "wealth_ex_best_month":np.expm1(monthly[x].sum()-monthly.loc[best,x]),"best_month":best})
    frame=pd.DataFrame(gates)
    frame.to_csv(at/"economic_gate.csv",index=False)
    pd.DataFrame(conc).to_csv(at/"concentration.csv",index=False)
    return frame.set_index("experiment")


def analyze(project,root,status):
    phases=[stage_analysis(project,root,s,status) for s in STAGES]
    rows=[]
    for code,(factor,mode) in FORMAL.items():
        base={"experiment":code,"factor":factor,"mode":mode,"auto_promote":False}
        if status[factor]!="COMPLETE":
            rows.append({**base,"decision":status[factor]})
            continue
        a,b=(x.loc[code] for x in phases)
        passed=[r.gate=="PASS" for r in (a,b)]
        stat=[bool(r.statistical_support) for r in (a,b)]
        if all(passed) and all(stat):
            decision="CANDIDATE_FOR_FORWARD_VALIDATION"
        elif any(passed) or any(x[f"wealth_{S0}"]>0 for x in (a,b)):
            decision="OBSERVE_UNCERTAIN"
        else:
            decision="NOT_SUPPORTED"
        rows.append({**base,"decision":decision,"history_gate":passed[0],"extension_gate":passed[1],
                     "history_test":stat[0],"extension_test":stat[1]})
    df=pd.DataFrame(rows)
    df.to_csv(root/"factor_decisions.csv",index=False)
    return df
