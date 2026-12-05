"""Execute only the native R7 strategy, including phase-boundary marks."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
import pandas as pd
from first_board_hermes import fixed_sleeve_backtest as native

from core.local_executor import round7_fixed_sleeve_config, run_local_fixed_sleeve_backtest
from core.round27.io import write_json, write_parquet
from core.round28.backtest import account_metrics, orders, plan_frame
from core.round28_1.shared import ledger_index
from core.round7.risk import auction_and_style
from core.stock_readonly import sha256_file

from .baseline import PRED, SIG, apply_state, fuse, read, read_config, scale
from .contract import BASELINE_STRATEGY_ID, COSTS, E0, MATRIX, S0, STAGES, digest

MARKET = ROOT = DOMAIN = None
SIGNALS = {}
IDENTITIES = {}
RESUME = False


def verify_identity(row,folder):
    return all((folder/name).is_file() and sha256_file(folder/name)==item["sha256"] for name,item in row["books"].items())


def prepare_states(root,fit,data):
    p=root/"private/scopes"
    both={}
    for name,hashv in fit["scopes"].items():
        f=p/name
        if sha256_file(f)!=hashv:
            raise AssertionError(f"Unverified predictor {name}")
        both[f.stem]=pd.read_parquet(f)
    risk=pd.read_parquet(root/"data/risk_panel.parquet")
    shared=auction_and_style(risk)
    market=pd.read_parquet(root/"data/context.parquet")
    # Keep archived opening inputs in model inference and use the audited actual
    # opening quote for fusion. Open-gap provenance is verified independently.
    gaps=risk[SIG+["d1_open_gap"]]
    shared_hash=digest([data["data_version"],sha256_file(root/"data/risk_panel.parquet"),sha256_file(root/"data/context.parquet")])
    state_hashes={}
    for code,(five,ten) in MATRIX.items():
        names=(f"five_{five}",f"ten_{ten}")
        a=fuse(*(both[h] for h in names),gaps)
        s,state,rules=scale(a,market,shared)
        SIGNALS[code]=s
        path=root/"private/strategies"/code
        for name,frame in (("pre_risk_fused",a),("daily_risk",state),("signals",s)):
            write_parquet(path/f"{name}.parquet",frame)
        m=digest([fit["scopes"][f"{h}.parquet"] for h in names])
        IDENTITIES[code]={"data_version":data["data_version"],"model_identity":m,"five_head":five,"ten_head":ten,
                          "risk_input_identity":shared_hash,"risk_state_sha256":sha256_file(path/"daily_risk.parquet")}
        state_hashes[code]={**IDENTITIES[code],"rules":rules,"eligible_rows":len(a),"active_rows":len(s),
                            "fused_sha256":sha256_file(path/"pre_risk_fused.parquet")}
    write_json(root/"audit/execution_chains.json",{"status":"COMPLETE","matrix":state_hashes,"baseline_strategy_id":BASELINE_STRATEGY_ID,
               "order":"five/ten seed percentiles -> shared keys -> gap >= -0.01 -> days reranked 90/10 -> frozen clean_risk -> native Top2",
               "model_open_feature_keeps_original_historical_values":True,"risk_denominator_full_candidate_pool":len(risk)})


def _book(task, *, baseline=E0):
    stage,fee,code=task
    start,end=STAGES[stage]
    cfg=round7_fixed_sleeve_config()
    days=MARKET.calendar
    days=days[(days>=start)&(days<=end)]
    scores=SIGNALS[code].loc[lambda x:x["signal_date"].between(start,end)].reset_index(drop=True)
    folder=ROOT/stage/"books"/fee/code
    meta=folder/"summary.json"
    engine_identity=digest([DOMAIN,read_config(cfg),COSTS[fee],True])
    key=digest([stage,fee,code,engine_identity,IDENTITIES[code],pd.util.hash_pandas_object(scores,index=False).to_numpy().tolist()])
    if RESUME and meta.exists():
        previous=read(meta)
        if previous["book_key"]==key and verify_identity(previous,folder):
            return previous,True
    timer=time.monotonic()
    output=run_local_fixed_sleeve_backtest(scores,MARKET,start_date=start,end_date=end,config=cfg,
                                           validation_hooks={**COSTS[fee],"allow_terminal_open":True})
    tr=output["trades"]
    tr["net_pnl"]=tr["sell_proceeds"]-tr["buy_cost"]+tr["cash_dividend"]
    output["trades"]=tr
    pos=output["positions"]
    output["terminal"]=pos.loc[pos["trade_date"].eq(days[-1])].copy()
    output["plans"]=plan_frame(scores)
    o=orders(output,output["plans"],days)
    o.loc[o["side"].eq("buy") & o["reason"].isna() & o["status"].eq("REJECTED"),"reason"]="NO_NATIVE_FILL_AVAILABLE"
    output["orders"]=o
    output["nav"],metrics=account_metrics(output,days)
    elapsed=(days[-1]-days[0]).days
    metrics["cagr"]=(metrics["terminal_nav"]/300_000)**(365.25/elapsed)-1
    metrics["calendar_years"]=elapsed/365.25
    metrics["dd_recovery_calendar_days"]=(pd.Timestamp(metrics["dd_recovery"])-pd.Timestamp(metrics["dd_trough"])).days if metrics["dd_recovery"] else None
    if (not tr["entry_date"].isin(days).all() or not tr["actual_exit_date"].isin(days).all()
        or (o["side"].eq("buy") & o["status"].eq("FILLED") & ~o["execution_date"].isin(days)).any()):
        raise AssertionError("Phase account uses an out-of-phase trade")
    reader={}
    for name,frame in output.items():
        if isinstance(frame,pd.DataFrame):
            b=folder/f"{name}.parquet"
            write_parquet(b,frame)
            reader[b.name]={"rows":len(frame),"sha256":sha256_file(b),"bytes":b.stat().st_size}
    write_json(folder/"engine_report.json",output["report"])
    row={**metrics,**IDENTITIES[code],"baseline_strategy_id":BASELINE_STRATEGY_ID,"baseline_experiment_id":baseline,"experiment":code,
         "experiment_id":code,"stage":stage,"fee":fee,"execution_identity":engine_identity,"primary_comparator_id":baseline,
         "book_key":key,"books":reader,"runtime_seconds":round(time.monotonic()-timer,3)}
    write_json(meta,row)
    print(stage,fee,code,f"{row['terminal_nav']:,.2f}",flush=True)
    return row,False


def setup_market(root, data):
    global MARKET, DOMAIN
    m=root/"data/market.parquet"
    if sha256_file(m)!=data["materialized"]["data/market.parquet"]:
        raise AssertionError("Whole market bars mismatch")
    bars=pd.read_parquet(m)
    MARKET=native.prepare_fixed_sleeve_market(bars)
    DOMAIN=digest([sha256_file(m),sha256_file(Path(native.__file__)),sha256_file(Path(__file__)),
                   sha256_file(root/"audit/preregistration.json")])
    return len(bars)


def old_comparison(project,root):
    old=project/"result/round27/2026-01-01_2026-11-30/strategies"/BASELINE_STRATEGY_ID
    new=root/"stage2_2026_0101_1130/books"/S0/E0
    norm=lambda d:pd.read_parquet(d/"trades.parquet")
    a,b=norm(old),norm(new)
    keys=SIG+["entry_date","actual_exit_date"]
    paired=a[keys].merge(b[keys],on=keys,how="outer",indicator=True,validate="one_to_one")
    nav_a,nav_b=(pd.read_parquet(x/"nav.parquet").set_index("trade_date")["total_asset"] for x in (old,new))
    pd.testing.assert_index_equal(nav_a.index,nav_b.index)
    current=read(new/"summary.json")
    original=read(old/"report.json")["metrics"]
    s0=pd.read_parquet(root/"private/strategies"/E0/"signals.parquet").query("signal_date >= '2026-01-01'")
    s1=pd.read_parquet(old/"signals.parquet")
    shifts=s0.merge(s1,on=SIG,how="outer",indicator=True,suffixes=("_r30","_round27"),validate="one_to_one")
    risk_changed=shifts.loc[shifts["_merge"].eq("both")&shifts["allocation_multiplier_r30"].ne(shifts["allocation_multiplier_round27"])]
    dates=set(risk_changed["signal_date"])
    write_json(root/"audit/round27_to_corrected_comparison.json",{"status":"COMPLETE",
               "old_asset":float(nav_a.iloc[-1]),"new_asset":float(nav_b.iloc[-1]),"delta_cny":float(nav_b.iloc[-1]-nav_a.iloc[-1]),
               "max_abs_daily_delta_cny":float((nav_b-nav_a).abs().max()),"legacy_terminal_positions":original["terminal_positions"],
               "corrected_terminal_positions":current["terminal_positions"],"trade_event_matches":paired["_merge"].value_counts().to_dict(),
               "signal_matches":shifts["_merge"].value_counts().to_dict(),"risk_multiplier_changed_common_signal_days":len(dates),
               "known_changes":["verified open-only auction status and gap","original untruncated seed candidate sets through July 1",
                                "frozen threshold reuse","phase-end buy permission restricted to actual in-window D+1"]})


def execute(project,root,workers,resume):
    global ROOT,RESUME
    ROOT,RESUME=root,resume
    fit=read(root/"audit/training.json")
    data=read(root/"audit/data_sources.json")
    scope=digest([fit["scopes"],data["data_version"],sha256_file(Path(__file__))])
    index=root/"audit/accounts.json"
    if resume and index.exists():
        previous=read(index)
        if previous["scope"]==scope and all(verify_identity(r,root/r["stage"]/"books"/r["fee"]/r["experiment"])
              for stage in STAGES for r in read(root/stage/"book_index.json")):
            return previous
    prepare_states(root,fit,data)
    rows_market=setup_market(root,data)
    tasks=[(stage,fee,code) for stage in STAGES for fee in COSTS for code in MATRIX]
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("fork")) as pool:
        done=list(pool.map(_book,tasks))
    rows=[r for r,_ in done]
    if len(rows)!=272:
        raise AssertionError("Main account matrix is incomplete")
    for stage in STAGES:
        write_json(root/stage/"book_index.json",[r for r in rows if r["stage"]==stage])
    ledger_index(root,rows)
    old_comparison(project,root)
    report={"status":"COMPLETE","scope":scope,"main_accounts":len(rows),"new_accounts_this_resume":sum(not cache for _,cache in done),
            "resumed_accounts":sum(cache for _,cache in done),"equivalent_references":0,"legacy_accounts_used":0,"whole_market_rows":rows_market,
            "baseline_strategy_id":BASELINE_STRATEGY_ID,"execution_gates_at_engine":None}
    write_json(index,report)
    return report


def risk_counterfactual(root, winners, workers, resume):
    if not winners:
        write_json(root/"audit/clean_risk_counterfactual.json",{"status":"NOT_TRIGGERED","books":0})
        return
    global ROOT,RESUME
    ROOT,RESUME=root,resume
    if MARKET is None:
        setup_market(root,read(root/"audit/data_sources.json"))
    shared=pd.read_parquet(root/"private/strategies"/E0/"daily_risk.parquet")
    source=read(root/"audit/execution_chains.json")["matrix"]
    tasks=[]
    for x in winners:
        case=f"{x}_E0_RISK"
        pre=pd.read_parquet(root/"private/strategies"/x/"pre_risk_fused.parquet")
        SIGNALS[case]=apply_state(pre,shared)
        IDENTITIES[case]={k:source[x][k] for k in ("data_version","model_identity","five_head","ten_head","risk_input_identity")}
        IDENTITIES[case]["risk_state_sha256"]=source[E0]["risk_state_sha256"]
        tasks.extend((stage,S0,case) for stage in STAGES)
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("fork")) as pool:
        done=list(pool.map(_book,tasks))
    rows=[]
    for item,_ in done:
        x=item["experiment"].removesuffix("_E0_RISK")
        baseline=read(root/item["stage"]/"books"/S0/x/"summary.json")
        rows.append({**{k:v for k,v in item.items() if k!="books"},"source_experiment":x,
                     "candidate_wealth_delta_cny":item["terminal_nav"]-baseline["terminal_nav"],
                     "candidate_delta_sharpe":item["sharpe"]-baseline["sharpe"]})
    pd.DataFrame(rows).to_csv(root/"diagnostics/clean_risk_counterfactual.csv",index=False)
    write_json(root/"audit/clean_risk_counterfactual.json",{"status":"COMPLETE","books":len(rows),"source_candidates":winners})
