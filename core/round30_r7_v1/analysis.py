"""Ledger-matched attribution, paired inference and pre-registered decisions."""
import numpy as np
import pandas as pd

from core.local_executor import STAMP_TAX_CUTOVER
from core.round27.io import write_json, write_parquet
from core.round28.analysis import _boot_metrics, _changed, figures, inference, periods, sample_indices
from core.round28_1.lots import fills
from core.stock_readonly import sha256_file

from .baseline import SIG, read
from .contract import ALPHA, COSTS, E0, ECONOMIC, FROZEN_GATES as GATES, MATRIX, NOISES, S0, STAGES
from .accounts import risk_counterfactual

DELTAS=("cagr","sharpe","total_return","max_dd","terminal_nav","completed_trades","buy_fills","win_rate",
        "mean_trade_net","average_holding_sessions","turnover","average_exposure","average_cash_ratio","trading_costs",
        "rejected_orders","terminal_positions","unrealized_pnl","commission","transfer_fee","stamp_tax","slippage_cost",
        "dd_recovery_calendar_days")


def lot_identity(folder):
    lot=fills(folder).reset_index().set_index(SIG,verify_integrity=True).sort_index()
    return lot.assign(net_return=lot["net_pnl"]/(lot["notional"]+lot["commission"]+lot["transfer_fee"]))


def symmetric(a,b):
    return pd.DataFrame({"quantity_effect":(b["quantity"]-a["quantity"])*(a["raw_profit_per_share"]+b["raw_profit_per_share"])/2,
                       "per_share_effect":(b["raw_profit_per_share"]-a["raw_profit_per_share"])*(a["quantity"]+b["quantity"])/2,
                       "fee_effect":a["explicit_fees"]-b["explicit_fees"],
                       "slippage_effect":a["slippage_cny"]-b["slippage_cny"]})


def match_lots(a,b,difference):
    keys=a.index.intersection(b.index)
    pa,pb=a.loc[keys],b.loc[keys]
    booked=pa["state"].eq("CLOSED")&pb["state"].eq("CLOSED")
    left,right=pa.loc[booked],pb.loc[booked]
    dropped=a.loc[a.index.difference(b.index)]
    added=b.loc[b.index.difference(a.index)]
    dq=symmetric(left,right)
    common_pnl=right["net_pnl"]-left["net_pnl"]
    np.testing.assert_allclose(dq.sum(axis=1),common_pnl,atol=1e-6,rtol=0)
    added_closed=added.loc[added["state"].eq("CLOSED"),"net_pnl"].sum()
    dropped_closed=dropped.loc[dropped["state"].eq("CLOSED"),"net_pnl"].sum()
    terminal=(added["net_pnl"].sum()-added_closed)-(dropped["net_pnl"].sum()-dropped_closed)
    terminal+=(pb.loc[~booked,"net_pnl"]-pa.loc[~booked,"net_pnl"]).sum()
    main=added_closed-dropped_closed+dq.sum().sum()+terminal
    if abs(difference-main)>1e-5:
        raise AssertionError(f"R7 wealth fails lot reconciliation: {difference-main}")
    dq=dq.join(pa[["quantity","selection_rank","state"]].add_suffix("_base"),how="outer").join(
        pb[["quantity","selection_rank","state"]].add_suffix("_candidate"),how="outer")
    switches=pd.concat([added["net_pnl"],-dropped["net_pnl"]])
    top5=switches.loc[switches.abs().nlargest(5).index].sum()
    return {"delta_terminal_wealth_cny":difference,"new_fills":len(added),"deleted_fills":len(dropped),"common_fills":len(keys),
            "common_rank_changes":int(pa["selection_rank"].ne(pb["selection_rank"]).sum()),
            "common_quantity_changes":int(pa["quantity"].ne(pb["quantity"]).sum()),
            "common_exit_changes":int(pa["actual_exit_date"].fillna(pd.Timestamp.max).ne(pb["actual_exit_date"].fillna(pd.Timestamp.max)).sum()),
            "new_closed_pnl_cny":added_closed,"deleted_closed_pnl_cny":dropped_closed,
            **{k+"_cny":v for k,v in dq[["quantity_effect","per_share_effect","fee_effect","slippage_effect"]].sum().items()},
            "terminal_and_state_transition_cny":terminal,
            "raw_terminal_mark_pnl_difference_cny":b.loc[b["state"].eq("TERMINAL"),"net_pnl"].sum()-a.loc[a["state"].eq("TERMINAL"),"net_pnl"].sum(),
            "other_cash_cny":0.0,"reconciliation_error_cny":difference-main,
            "new_equal_weight_net":added["net_return"].mean(),"deleted_equal_weight_net":dropped["net_return"].mean(),
            "common_candidate_equal_weight_net":pb["net_return"].mean(),"common_e0_equal_weight_net":pa["net_return"].mean(),
            "max_gain_lot_cny":b["net_pnl"].max(),"max_loss_lot_cny":b["net_pnl"].min(),
            "top5_changed_lots_signed_cny":top5},dq


def plans_deltas(a,b):
    return {f"top{rank}_plan_change_days":_changed(
        a.loc[a["selection_rank"].eq(rank)].set_index("signal_date")["instrument_id"],
        b.loc[b["selection_rank"].eq(rank)].set_index("signal_date")["instrument_id"]) for rank in (1,2)}


def risk_deltas(a,b):
    joined=pd.concat([a.set_index("signal_date")["allocation_multiplier"],b.set_index("signal_date")["allocation_multiplier"]],
                      axis=1,keys=["e0","candidate"]).fillna(0.)
    return {"risk_multiplier_change_days":int(joined["e0"].ne(joined["candidate"]).sum()),
            "risk_candidate_only_active":int((joined["e0"].eq(0)&joined["candidate"].gt(0)).sum()),
            "risk_e0_only_active":int((joined["e0"].gt(0)&joined["candidate"].eq(0)).sum()),
            "risk_multiplier_delta_mean":(joined["candidate"]-joined["e0"]).mean()}


def fee_check(stage,fee,code,tape,trade):
    b=tape.loc[tape["side"].eq("buy")]
    actual=10_000*b["slippage_cost"]/(b["notional"]-b["slippage_cost"])
    expected=12.3+COSTS[fee].get("buy_extra_slippage_bps",0)
    np.testing.assert_allclose(b["entry_slippage_bps"],expected,atol=1e-10,rtol=0)
    if actual.gt(expected+1e-8).any():
        raise AssertionError("Adverse slippage above nominal cap")
    early=trade["actual_exit_date"].lt(STAMP_TAX_CUTOVER)&COSTS[fee].get("historical_stamp_tax",False)
    taxes=trade["exit_price"]*trade["exit_quantity"]*np.where(early,.001,.0005)
    np.testing.assert_allclose(trade["stamp_tax"],taxes,atol=1e-8,rtol=0)
    np.testing.assert_allclose(np.sort(tape.loc[tape["side"].eq("sell"),"stamp_tax"]),np.sort(taxes),atol=1e-8,rtol=0)
    return {"stage":stage,"fee":fee,"experiment":code,"realized_mean_buy_bps":actual.mean(),"nominal_buy_bps":expected,
            "buy_clipped":int(actual.lt(expected-1e-8).sum()),"sells_10bp":int(early.sum()),
            "sells_5bp":len(trade)-int(early.sum()),"actual_tax":float(taxes.sum())}


def concentration(month,year,stage,code,lot):
    best=month.nlargest(2)
    yrs=year.nlargest(2)
    return {"stage":stage,"experiment":code,"positive_months":int(month.gt(0).sum()),"positive_years":int(year.gt(0).sum()),
            "improved_months":"/".join(month.index[month.gt(0)]),"improved_years":"/".join(year.index[year.gt(0)]),
            "strongest_two_months":"/".join(best.index),"exclude_strongest_2_months_relative_wealth":np.expm1(month.sum()-best.sum()),
            "strongest_years":"/".join(yrs.index),"best_month_log_wealth":float(best.iloc[0]),
            "largest_gain_cny":lot["max_gain_lot_cny"],"largest_loss_cny":lot["max_loss_lot_cny"],
            "top5_changed_lots_signed_cny":lot["top5_changed_lots_signed_cny"]}


def statistical_pass(row,spa):
    return bool(row["daily_return_observed"]>0 and row["delta_mean_p025"]>0 and row["holm_p_one_sided"]<=ALPHA
                and spa["p_values"]["consistent"]<=ALPHA)


def analyze_stage(project,root,stage):
    at=root/stage
    rows=read(at/"book_index.json")
    metrics=pd.DataFrame([{k:v for k,v in r.items() if k!="books"} for r in rows])
    pivot=metrics.set_index(["fee","experiment"],verify_integrity=True)
    start,end=STAGES[stage]
    risk={x:pd.read_parquet(root/"private/strategies"/x/"daily_risk.parquet").query("signal_date >= @start and signal_date <= @end") for x in MATRIX}
    curves,lot_rows,order_rows,fees,rejects=[],[],[],[],[]
    for fee in COSTS:
        equity={}
        base_dir=at/"books"/fee/E0
        base=lot_identity(base_dir)
        a_plans=pd.read_parquet(base_dir/"plans.parquet")
        for code in MATRIX:
            dest=at/"books"/fee/code
            pdnav=pd.read_parquet(dest/"nav.parquet").set_index("trade_date")["total_asset"]
            equity[code]=pdnav
            f=pd.read_parquet(dest/"costs.parquet")
            t=pd.read_parquet(dest/"trades.parquet")
            fees.append(fee_check(stage,fee,code,f,t))
            if code!=E0:
                lot=lot_identity(dest)
                diff=pivot.loc[(fee,code),"terminal_nav"]-pivot.loc[(fee,E0),"terminal_nav"]
                proof,matched=match_lots(base,lot,diff)
                write_parquet(root/"private"/"common_lot_deltas"/stage/fee/f"{code}.parquet",matched.reset_index())
                lot_rows.append({"fee":fee,"experiment":code,**proof})
                plans=pd.read_parquet(dest/"plans.parquet")
                order_rows.append({"fee":fee,"experiment":code,**plans_deltas(a_plans,plans),**risk_deltas(risk[E0],risk[code]),
                      "new_fills":proof["new_fills"],"deleted_fills":proof["deleted_fills"],"rank_switches":proof["common_rank_changes"],
                      "changed_shares_lots":proof["common_quantity_changes"],
                      "target_budget_delta_cny":lot["target_name_budget"].sum()-base["target_name_budget"].sum(),
                      "actual_invested_delta_cny":lot["notional"].sum()-base["notional"].sum(),
                      "share_count_delta":lot["quantity"].sum()-base["quantity"].sum()})
            rejections=pd.read_parquet(dest/"rejections.parquet")
            for key,value in rejections.groupby(["event","reason"],dropna=False).size().items():
                rejects.append({"fee":fee,"experiment":code,"event":key[0],"reason":key[1],"records":value})
        curve=pd.DataFrame(equity)
        if curve.isna().any().any():
            raise AssertionError("Incomparable account dates")
        fname="daily_nav.csv" if fee==S0 else f"daily_nav_{fee}.csv"
        curve.to_csv(at/fname,float_format="%.10f")
        curves.append(curve)
    if stage.startswith("stage2"):
        pd.testing.assert_frame_equal(curves[0],curves[-1],check_exact=True)
    dnav=curves[0]
    hist=stage.startswith("stage1")
    month,year=(periods(dnav,freq) for freq in ("M","Y"))
    month.to_csv(at/"monthly_returns.csv")
    year.to_csv(at/"yearly_returns.csv")
    figures(dnav,at,main=MATRIX,baseline=E0)
    boot,spa=inference(dnav,project,main={E0:None,**ECONOMIC},baseline=E0,calendar_years=pivot.loc[(S0,E0),"calendar_years"])
    boot.to_csv(at/"paired_bootstrap.csv",index=False)
    write_json(at/"spa.json",spa)
    noise_records=[]
    nr=dnav.pct_change().iloc[1:]
    bindex=sample_indices(len(nr))
    for code in NOISES:
        values=_boot_metrics(nr[code].to_numpy(),bindex,pivot.loc[(S0,E0),"calendar_years"])-_boot_metrics(
              nr[E0].to_numpy(),bindex,pivot.loc[(S0,E0),"calendar_years"])
        noise_records.append({"experiment":code,"observed_delta_sharpe":pivot.loc[(S0,code),"sharpe"]-pivot.loc[(S0,E0),"sharpe"],
               "observed_delta_return":pivot.loc[(S0,code),"total_return"]-pivot.loc[(S0,E0),"total_return"],
               "delta_sharpe_95":np.quantile(values[:,1],[.025,.975]).tolist(),
               "delta_return_95":np.quantile(values[:,5],[.025,.975]).tolist(),"draws":len(values)})
    write_json(at/"noise_paired_bootstrap.json",noise_records)
    lots=pd.DataFrame(lot_rows)
    lot0=lots.query("fee == @S0").set_index("experiment")
    lots.to_csv(at/"lot_attribution.csv",index=False)
    pd.DataFrame(order_rows).to_csv(at/"trade_attribution.csv",index=False)
    pd.DataFrame(fees).to_csv(at/"realized_fee_verification.csv",index=False)
    pd.DataFrame(rejects).to_csv(at/"rejection_reasons.csv",index=False)
    for name in DELTAS:
        metrics[f"delta_{name}"]=metrics[name]-metrics["fee"].map(pivot.xs(E0,level="experiment")[name])
    log_month=np.log1p(month).sub(np.log1p(month[E0]),axis=0)
    log_year=np.log1p(year).sub(np.log1p(year[E0]),axis=0)
    boot=boot.set_index("experiment")
    decisions,peaks=[],[]
    for code in MATRIX:
        if code==E0:
            decisions.append({"experiment":code,"stage_gate":"BASELINE"})
            continue
        a,b=pivot.loc[(S0,code)],pivot.loc[(S0,E0)]
        realized=lot0.loc[code]
        outside=float(log_month.loc[~log_month.index.str.startswith(("2024","2025")),code].sum()) if hist else None
        gains={f"wealth_{f}":float(pivot.loc[(f,code),"terminal_nav"]/pivot.loc[(f,E0),"terminal_nav"]-1) for f in COSTS}
        flags={"sharpe_pass":a.sharpe-b.sharpe>GATES["delta_sharpe_strictly_gt"],
               "cagr_pass":a.cagr-b.cagr>=GATES["delta_calendar_cagr_gte"],
               "wealth_pass":gains[f"wealth_{S0}"]>=GATES["relative_terminal_wealth_gte"],
               "drawdown_pass":b.max_dd-a.max_dd<=GATES["max_drawdown_worsens_lte"],
               "actual_fills_pass":realized[["new_fills","deleted_fills","common_rank_changes"]].sum()>0,
               "fee_persistence":all(x>0 for x in gains.values())}
        passed=all(flags.values()) and (not hist or outside>0)
        verdict="DIAGNOSTIC_NOISE" if code in NOISES else "ECONOMIC_GATE_PASS" if passed else "ECONOMIC_GATE_FAIL"
        decisions.append({"experiment":code,"stage_gate":verdict,**flags,**gains,"ex2024_2025_log_wealth":outside,
                          "ex2024_2025_pass":outside>0 if hist else "NOT_APPLICABLE",
                          "statistical_pass":statistical_pass(boot.loc[code],spa) if code in ECONOMIC else "NOT_APPLICABLE"})
        peaks.append(concentration(log_month[code],log_year[code],stage,code,realized))
    gate=pd.DataFrame(decisions)
    gate.to_csv(at/"economic_gate.csv",index=False)
    metrics=metrics.merge(gate[["experiment","stage_gate"]],on="experiment",validate="many_to_one")
    metrics["decision"]=metrics["stage_gate"]
    metrics.to_csv(at/"cost_scenarios.csv",index=False)
    metrics.query("fee == @S0").to_csv(at/"summary.csv",index=False)
    pd.DataFrame(peaks).to_csv(at/"concentration.csv",index=False)
    files={f.name:sha256_file(f) for f in at.iterdir() if f.suffix in (".csv",".png",".json") and f.name!="analysis_verification.json"}
    write_json(at/"analysis_verification.json",{"files":files,"book_sha256":sha256_file(at/"book_index.json")})


def analyze(project,root,resume):
    tables=[]
    for stage in STAGES:
        path=root/stage
        review=path/"analysis_verification.json"
        verified=read(review) if resume and review.exists() else {}
        if not verified or verified["book_sha256"]!=sha256_file(path/"book_index.json") or not all(
            (path/name).exists() and sha256_file(path/name)==h for name,h in verified["files"].items()):
            analyze_stage(project,root,stage)
        tables.append(pd.read_csv(path/"economic_gate.csv").set_index("experiment"))
    rows,winners=[],[]
    for code in ECONOMIC:
        a,b=(t.loc[code] for t in tables)
        ok=[x["stage_gate"]=="ECONOMIC_GATE_PASS" for x in (a,b)]
        stats=[str(x["statistical_pass"]).lower()=="true" for x in (a,b)]
        if all(ok):
            winners.append(code)
        status="CANDIDATE_FOR_FORWARD_VALIDATION" if all(ok) and all(stats) else (
            "LOCAL_OR_UNCERTAIN" if any(x[f"wealth_{S0}"]>0 for x in (a,b)) else "NOT_SUPPORTED")
        rows.append({"experiment_id":code,"factor":code.split("_")[1],"scope":code.split("_")[2],
                     "historical_economic_pass":ok[0],"extension_economic_pass":ok[1],
                     "historical_statistical_pass":stats[0],"extension_statistical_pass":stats[1],
                     "historical_relative_wealth":a[f"wealth_{S0}"],"extension_relative_wealth":b[f"wealth_{S0}"],"status":status})
    pd.DataFrame(rows).to_csv(root/"factor_decisions.csv",index=False)
    risk_counterfactual(root,winners,8,resume)
    return rows
