"""Calculate paired accounts, lot contributions, the sole noise control and gates."""

import json

import numpy as np
import pandas as pd

from core.local_executor import STAMP_TAX_CUTOVER
from core.round27.io import write_json, write_parquet
from core.round28.analysis import _boot_metrics, attribution, figures, inference, periods, sample_indices
from core.round28_1.lots import decompose
from core.stock_readonly import sha256_file

from .contract import COSTS, E0, ECONOMIC, EXPERIMENTS, FROZEN_GATES, NOISE, S0, STAGES
from .legacy import ranks

DELTA_FIELDS = (
    "cagr","sharpe","total_return","max_dd","terminal_nav","completed_trades","buy_fills","win_rate",
    "mean_trade_net","average_holding_sessions","turnover","average_exposure","average_cash_ratio",
    "trading_costs","rejected_orders","terminal_positions","unrealized_pnl","commission","transfer_fee","stamp_tax",
    "slippage_cost","market_gate_rejected_signals","open_gap_rejections","drawdown_recovery_calendar_days",
)


def noise_evidence(curve, years):
    returns=curve[[E0,NOISE]].pct_change().iloc[1:]
    index=sample_indices(len(returns))
    x=_boot_metrics(returns[NOISE].to_numpy(),index,years)-_boot_metrics(returns[E0].to_numpy(),index,years)
    return {"id":NOISE,"role":"single fixed diagnostic; excluded from 10-candidate Holm, SPA and promotion",
            "differentials":{"delta_sharpe_95":[float(y) for y in np.quantile(x[:,1],[.025,.975])],
                             "delta_total_return_95":[float(y) for y in np.quantile(x[:,5],[.025,.975])],
                             "delta_calendar_CAGR_95":[float(y) for y in np.quantile(x[:,2],[.025,.975])]},
            "paired_bootstrap_draws":len(x)}


def gap_review(stage,root):
    fixed=root/"data/market.parquet"
    bars = pd.read_parquet(fixed,columns=["trade_date","instrument_id","open","pre_close","close"])
    quotes = bars.set_index(["trade_date","instrument_id"], verify_integrity=True)
    old=root/stage/"books"/S0
    lines=[]
    for code in EXPERIMENTS:
        plan=pd.read_parquet(old/code/"orders.parquet")
        d=plan.loc[plan["side"].eq("buy") & plan["scheduled_date"].notna(),
                   ["signal_date","scheduled_date","instrument_id","status"]].copy()
        entry = pd.MultiIndex.from_frame(d[["scheduled_date","instrument_id"]])
        signal = pd.MultiIndex.from_frame(d[["signal_date","instrument_id"]])
        d[["open","pre_close"]] = quotes[["open","pre_close"]].reindex(entry).to_numpy()
        d["close"] = quotes["close"].reindex(signal).to_numpy()
        base=d["close"].gt(0)&d["pre_close"].gt(0)&d["open"].gt(0)
        oldgap=d["open"]/d["close"]-1
        unused=d["open"]/d["pre_close"]-1
        different=base&~np.isclose(d["close"],d["pre_close"],atol=.005,rtol=0)
        crosses=different&oldgap.between(-.02,.07).ne(unused.between(-.02,.07))
        lines.append({"experiment":code,"planned_with_prices":int(base.sum()),"plans_with_changed_reference":int(different.sum()),
                      "gap_band_diff_using_next_preclose":int(crosses.sum()),
                      "filled_plans_with_changed_reference":int((different&d["status"].eq("FILLED")).sum())})
    return lines



def actual_fee_rows(stage, fee, code, costs, trades):
    buys = costs.loc[costs["side"].eq("buy")]
    sells = costs.loc[costs["side"].eq("sell")]
    expected_buy = 12.3 + COSTS[fee].get("buy_extra_slippage_bps", 0)
    np.testing.assert_allclose(buys["entry_slippage_bps"], expected_buy, atol=1e-11, rtol=0)
    actual_buy = 10_000 * buys["slippage_cost"] / (buys["notional"] - buys["slippage_cost"])
    clipped = actual_buy.lt(expected_buy - 1e-8)
    if actual_buy.gt(expected_buy + 1e-8).any():
        raise AssertionError("Actual adverse slip exceeds the modeled price")
    tax = trades["actual_exit_date"].lt(STAMP_TAX_CUTOVER) & bool(COSTS[fee].get("historical_stamp_tax"))
    expected_tax = np.where(tax, 10, 5)
    sell_notional = trades["exit_quantity"] * trades["exit_price"]
    np.testing.assert_allclose(trades["stamp_tax"], sell_notional * expected_tax / 10_000, atol=1e-7, rtol=0)
    np.testing.assert_allclose(np.sort(sells["stamp_tax"]), np.sort(trades["stamp_tax"]), atol=1e-7, rtol=0)
    np.testing.assert_allclose(buys["stamp_tax"], 0, atol=1e-10, rtol=0)
    return {"stage":stage, "fee":fee, "experiment":code, "buy_fills":len(buys),
            "nominal_buy_slippage_bp":expected_buy, "actual_buy_mean_bp":actual_buy.mean(),
            "actual_buy_min_bp":actual_buy.min(), "actual_buy_max_bp":actual_buy.max(),
            "buy_fills_price_cap_clipped":int(clipped.sum()), "sells_10bp":int(tax.sum()),
            "sells_5bp":len(sells)-int(tax.sum()), "stamp_tax_cny":sells["stamp_tax"].sum()}


def analyze_stage(project,root,stage):
    folder=root/stage
    rows=json.loads((folder/"book_index.json").read_text())
    contents=pd.DataFrame([{k:v for k,v in r.items() if k!="books"} for r in rows])
    contents["drawdown_recovery_calendar_days"] = (
        pd.to_datetime(contents["dd_recovery"]) - pd.to_datetime(contents["dd_trough"])
    ).dt.days
    by=contents.set_index(["fee","experiment"],verify_integrity=True)
    equity={fee:{} for fee in COSTS}
    lots, trades, costs, fee_checks, details=[],[],[],[],[]
    for r in rows:
        code,fee=r["experiment"],r["fee"]
        q=folder/"books"/fee/code
        b=folder/"books"/fee/E0
        equity[fee][code]=pd.read_parquet(q/"nav.parquet").set_index("trade_date")["total_asset"]
        closed = pd.read_parquet(q/"trades.parquet", columns=["actual_exit_date","exit_quantity","exit_price","stamp_tax"])
        fee_checks.append(actual_fee_rows(stage,fee,code,pd.read_parquet(q/"costs.parquet"),closed))
        if code!=E0:
            decomposition, matched=decompose(b,q)
            detail_path = root/"private"/"matched_lot_attribution"/stage/fee/f"{code}.parquet"
            write_parquet(detail_path,matched.reset_index())
            details.append({"experiment":code,"fee":fee,"rows":len(matched),"sha256":sha256_file(detail_path),
                            "server_relative_path":str(detail_path.relative_to(root))})
            lots.append({"experiment":code,"fee":fee,**decomposition})
            # Engine order comparison computes actual Top1 by signal, regardless of exit-day changes.
            traded=attribution(b,q)
            trades.append({"experiment":code,"fee":fee,**traded})
        if fee!=S0:
            stressed=attribution(folder/"books"/S0/code,q)
            costs.append({"experiment":code,"fee":fee,**stressed})
    fee_returns = []
    for fee, values in equity.items():
        fee_curve = pd.DataFrame(values)
        if fee_curve.isna().any().any():
            raise AssertionError("Native accounts cannot omit a phase date")
        fname = "daily_nav.csv" if fee == S0 else f"daily_nav_{fee}.csv"
        fee_curve.to_csv(folder/fname,float_format="%.10f")
        for freq, label in (("M","month"), ("Y","year")):
            fee_returns.append(periods(fee_curve,freq).reset_index().melt(
                id_vars="period",var_name="experiment",value_name="return").assign(fee=fee,period_kind=label))
    pd.concat(fee_returns,ignore_index=True).to_csv(folder/"all_fee_period_returns.csv",index=False)
    if stage.startswith("stage2"):
        tax_fee = next(fee for fee, cfg in COSTS.items() if cfg.get("historical_stamp_tax"))
        pd.testing.assert_frame_equal(pd.DataFrame(equity[S0]), pd.DataFrame(equity[tax_fee]))
    curve=pd.DataFrame(equity[S0])
    pd.DataFrame(fee_checks).to_csv(folder/"realized_fee_verification.csv",index=False)
    monthly,yearly=(periods(curve,k) for k in ("M","Y"))
    monthly.to_csv(folder/"monthly_returns.csv")
    yearly.to_csv(folder/"yearly_returns.csv")
    figures(curve,folder,main=EXPERIMENTS,baseline=E0)
    y=float(by.loc[(S0,E0),"calendar_years"])
    boot,spa=inference(curve,project,main={E0:None,**ECONOMIC},baseline=E0,calendar_years=y)
    boot.to_csv(folder/"paired_bootstrap.csv",index=False)
    write_json(folder/"spa.json",spa)
    noise=noise_evidence(curve,y)
    write_json(folder/"noise_paired_bootstrap.json",noise)
    tr=pd.DataFrame(trades)
    tr.to_csv(folder/"trade_attribution.csv",index=False)
    pd.DataFrame(lots).to_csv(folder/"lot_attribution.csv",index=False)
    pd.DataFrame(details).to_csv(folder/"private_matched_lot_index.csv",index=False)
    pd.DataFrame(costs).to_csv(folder/"realized_cost_attribution.csv",index=False)
    for field in DELTA_FIELDS:
        comp=by.xs(E0,level="experiment")[field]
        contents[f"delta_{field}"]=contents[field]-contents["fee"].map(comp)
    relative_month=np.log1p(monthly).sub(np.log1p(monthly[E0]),axis=0)
    relative_year=np.log1p(yearly).sub(np.log1p(yearly[E0]),axis=0)
    verdicts=[]
    concentration=[]
    for code in EXPERIMENTS:
        if code==E0:
            verdicts.append({"experiment":E0,"decision":"BASELINE"})
            continue
        ref=by.loc[(S0,E0)]
        this=by.loc[(S0,code)]
        a=tr.loc[tr["experiment"].eq(code)&tr["fee"].eq(S0)].iloc[0]
        rel={f:float(by.loc[(f,code),"terminal_nav"]/by.loc[(f,E0),"terminal_nav"]-1) for f in COSTS}
        out_years=float(relative_year.loc[~relative_year.index.isin(["2024","2025"]),code].sum()) if stage.startswith("stage1") else None
        gate={
            "sharpe_pass":bool(this.sharpe-ref.sharpe>FROZEN_GATES["delta_sharpe_strictly_gt"]),
            "cagr_pass":bool(this.cagr-ref.cagr>=FROZEN_GATES["delta_calendar_cagr_gte"]),
            "wealth_pass":bool(rel[S0]>=FROZEN_GATES["relative_terminal_wealth_gte"]),
            "drawdown_pass":bool(ref.max_dd-this.max_dd<=FROZEN_GATES["max_drawdown_worsens_lte"]),
            "changed_top1_fills":int(a.top1_filled_changes), "identity_pass":bool(a.top1_filled_changes>0),
            "cost_sign_pass":all(x>0 for x in rel.values()),
            "outside_years_pass":bool(out_years>0) if out_years is not None else "NOT_APPLICABLE"}
        status="ECONOMIC_GATE_PASS" if all(v for v in gate.values() if isinstance(v,bool)) else "ECONOMIC_GATE_FAIL"
        if code==NOISE:
            status="DIAGNOSTIC_NOISE"
        verdicts.append({"experiment":code,"decision":status,**gate,
                         **{f"wealth_{f}": v for f,v in rel.items()}, "ex_2024_2025_log_wealth":out_years})
        m=relative_month[code]
        a=relative_year[code]
        best_m=m.nlargest(2)
        best_y=a.nlargest(2)
        concentration.append({"experiment":code,"positive_months":int(m.gt(0).sum()),"all_months":len(m),
                              "relative_log_wealth":m.sum(),"strongest_two_months":"/".join(best_m.index),
                              "exclude_strongest_2_months":float(m.sum()-best_m.sum()),
                              "strongest_two_years":"/".join(best_y.index) if stage.startswith("stage1") else "NOT_APPLICABLE",
                              "exclude_strongest_2_years":float(a.sum()-best_y.sum()) if stage.startswith("stage1") else np.nan})
    gates=pd.DataFrame(verdicts)
    contents=contents.merge(gates[["experiment","decision"]],on="experiment")
    contents["factor"]=contents["experiment"].map(EXPERIMENTS).fillna("original six")
    contents["head"]="single fs00263"
    contents.to_csv(folder/"cost_scenarios.csv",index=False)
    contents.loc[contents["fee"].eq(S0)].to_csv(folder/"summary.csv",index=False)
    gates.to_csv(folder/"economic_gate.csv",index=False)
    pd.DataFrame(concentration).to_csv(folder/"concentration.csv",index=False)
    pd.DataFrame(gap_review(stage,root)).to_csv(folder/"corporate_reference_gap_audit.csv",index=False)
    return set(gates.loc[gates["decision"].eq("ECONOMIC_GATE_PASS"),"experiment"])



def compare_seal_recovery(root):
    before=root/"private/pre_seal_recovery/scopes"
    if not before.is_dir():
        return
    records=[]
    stamp=json.loads((root/"audit/seal_source_recheck.json").read_text())
    for code in EXPERIMENTS:
        old,new=(pd.read_parquet(folder/f"{code}.parquet") for folder in (before,root/"private/scopes"))
        keys=["signal_date","instrument_id"]
        scored=old.merge(new,on=keys,how="outer",suffixes=("_before","_after"),indicator=True,validate="one_to_one")
        affected=scored["score_before"].ne(scored["score_after"])
        days=scored.loc[affected,"signal_date"]
        if not days.between(stamp["first_date"],stamp["last_date"]).all():
            raise AssertionError(f"Seal repair changed scores outside the affected date for {code}")
        old_top=ranks(old).loc[lambda x:x["rank"].eq(1)].set_index("signal_date")["instrument_id"]
        new_top=ranks(new).loc[lambda x:x["rank"].eq(1)].set_index("signal_date")["instrument_id"]
        records.append({"experiment":code,"shared_scores_changed":int((affected & scored["_merge"].eq("both")).sum()),
                        "added_scores":int(scored["_merge"].eq("right_only").sum()),"removed_scores":int(scored["_merge"].eq("left_only").sum()),
                        "top1_changed":int(old_top.reindex(new_top.index).ne(new_top).sum())})
    pd.DataFrame(records).to_csv(root/"audit/seal_correction_prediction_comparison.csv",index=False)


def analyze(project,root,resume):
    compare_seal_recovery(root)
    results=[]
    for stage in STAGES:
        folder=root/stage
        marker=folder/"analysis_verification.json"
        book=sha256_file(folder/"book_index.json")
        if resume and marker.exists():
            prev=json.loads(marker.read_text())
            if prev["book_index_sha256"]==book and all((folder/key).exists() and sha256_file(folder/key)==v for key,v in prev["files"].items()):
                results.append(set(prev["passing"]))
                continue
        done=analyze_stage(project,root,stage)
        files={f.name:sha256_file(f) for f in folder.iterdir() if f.suffix in (".csv",".json",".png") and f!=marker}
        write_json(marker,{"book_index_sha256":book,"files":files,"passing":sorted(done)})
        results.append(done)
    return sorted(results[0].intersection(results[1]))
