"""Native Top1 accounts, whole-market breadth, and fee/sizing ledgers."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from first_board_hermes import fixed_sleeve_backtest as official

from core.local_executor import baseline_fixed_sleeve_config, run_local_fixed_sleeve_backtest
from core.round27.io import write_json, write_parquet
from core.round28.backtest import account_metrics, orders
from core.round28.contract import digest
from core.round28_1.shared import ledger_index
from core.round28.data import calendar, sources
from core.stock_readonly import sha256_file

from .contract import COSTS, E0, EXPERIMENTS, S0, SEEDS, STAGES

MARKET = None
DAYS = None
ROOT = None
SCORES = {}
BOOK_KEY_PREFIX = None
RESUME = True


def market_prep(project, root):
    global MARKET, DAYS, BOOK_KEY_PREFIX
    old, new, _ = sources(project)
    DAYS = calendar(old, new)
    q = root/"data/market.parquet"
    checksum = sha256_file(q)
    base = json.loads((root/"audit/v1_forward.json").read_text())
    if checksum != base["inputs"]["market.parquet"]:
        raise RuntimeError("Full-market input hash differs from registration")
    mkt = pd.read_parquet(q)
    MARK = official.prepare_fixed_sleeve_market(mkt, ma_window=5)
    MARKET = MARK
    # Independent check of the effective ratio against all input rows with a valid previous close.
    mask = mkt["close"].notna() & mkt["pre_close"].gt(0)
    groups = mkt.loc[mask,["trade_date","close","pre_close"]].copy()
    groups["is_up"] = groups["close"].gt(groups["pre_close"])
    expected=groups.groupby("trade_date")["is_up"].mean()
    native=pd.Series(MARK.market_up_ratio).reindex(expected.index)
    np.testing.assert_allclose(native,expected,atol=1e-15,rtol=0)
    stats=groups.groupby("trade_date").agg(market_eligible=("is_up","size"), market_up_ratio=("is_up","mean"))
    stats.to_csv(root/"audit/full_market_breadth.csv")
    BOOK_KEY_PREFIX=digest([checksum, sha256_file(root/"audit/preregistration.json"),
                            sha256_file(Path(official.__file__)),sha256_file(Path(__file__))])
    write_json(root/"audit/full_market_execution.json",{"status":"COMPLETE","rows":len(mkt),
               "calendar_market_sessions":len(MARK.calendar),"market_input_sha256":checksum,
               "sizing":"30% whole account NAV marked at entry open; Top1 chosen before breadth and opening gap checks",
               "ratio_verified_all_daily":True,"archive_including_frozen_halt_denominator":True})
    return MARKET


def _plan(scores):
    p=scores.sort_values(["signal_date","score","instrument_id"],ascending=[True,False,True],kind="stable")
    p=p.groupby("signal_date",sort=False).head(1).copy()
    p["selection_rank"]=1
    p["allocation_multiplier"]=1.0
    return p


def decorate_order(result, plan, days):
    o=orders(result,plan,days)
    r=result["rejections"]
    if not r.empty:
        failed_market= set(r.loc[r["reason"].eq("market_up_ratio_below_min"),"signal_date"])
        missed=o["side"].eq("buy") & o["signal_date"].isin(failed_market)
        o.loc[missed,"reason"]="market_up_ratio_below_min"
    return o


def _execute(item):
    stage,fee,code,comparison=item
    begin,end=STAGES[stage]
    days=DAYS[(DAYS>=begin)&(DAYS<=end)]
    scores=SCORES[code]
    scores=scores.loc[scores["signal_date"].between(begin,end)].reset_index(drop=True)
    folder=ROOT/stage/"books"/fee/code
    summary=folder/"summary.json"
    key=digest([BOOK_KEY_PREFIX,stage,fee,code,pd.util.hash_pandas_object(scores,index=False).to_list()])
    if RESUME and summary.exists():
        saved=json.loads(summary.read_text())
        if saved["book_key"]==key and all((folder/n).exists() and sha256_file(folder/n)==m["sha256"] for n,m in saved["books"].items()):
            return saved
    t=time.monotonic()
    engine=run_local_fixed_sleeve_backtest(scores,MARKET,config=baseline_fixed_sleeve_config(),
                                         start_date=begin,end_date=end,
                                         validation_hooks={**COSTS[fee],"allow_terminal_open":True})
    tr=engine["trades"]
    if len(tr):
        tr["net_pnl"]=tr["sell_proceeds"]-tr["buy_cost"]+tr["cash_dividend"]
    else:
        tr=tr.reindex(columns=[*tr.columns,"net_pnl"])
    engine["trades"]=tr
    pos=engine["positions"]
    terminal=pos.loc[pos["trade_date"].eq(days[-1])] if len(pos) else pos
    engine["terminal"]=terminal.reindex(columns=list(dict.fromkeys([*terminal.columns,"unrealized_pnl"])))
    plan=_plan(scores)
    engine["plans"]=plan
    engine["orders"]=decorate_order(engine,plan,days)
    engine["nav"], metric=account_metrics(engine,days)
    elapsed=(days[-1]-days[0]).days/365.25
    metric["cagr"]=(metric["terminal_nav"]/300_000)**(1/elapsed)-1
    metric["calendar_years"]=elapsed
    metric["market_gate_rejected_signals"]=engine["report"]["metrics"]["market_gate_rejected_signals"]
    metric["open_gap_rejections"]=engine["report"]["metrics"]["open_gap_rejections"]
    inventory={}
    for part,frame in engine.items():
        if isinstance(frame,pd.DataFrame):
            path=folder/f"{part}.parquet"
            write_parquet(path,frame)
            inventory[path.name]={"sha256":sha256_file(path),"bytes":path.stat().st_size,"rows":len(frame)}
    write_json(folder/"engine_report.json",engine["report"])
    row={**metric,"stage":stage,"fee":fee,"experiment":code,"primary_comparator_id":comparison,
         "book_key":key,"books":inventory,"runtime_seconds":round(time.monotonic()-t,3)}
    write_json(summary,row)
    print(stage,fee,code,f"{row['terminal_nav']:,.2f}",flush=True)
    return row


def execute(project,root,workers,resume):
    global ROOT,RESUME,SCORES
    ROOT,RESUME=root,resume
    scope=root/"private/scopes"
    trained=json.loads((root/"audit/fit.json").read_text())
    SCORES={}
    for code in EXPERIMENTS:
        file=scope/f"{code}.parquet"
        if sha256_file(file)!=trained["scopes"][code]:
            raise AssertionError(f"score hash changed: {code}")
        SCORES[code]=pd.read_parquet(file)
    market_prep(project,root)
    jobs=[(stage,fee,code,E0) for stage in STAGES for fee in COSTS for code in EXPERIMENTS]
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("fork")) as ex:
        result=list(ex.map(_execute,jobs))
    for stage in STAGES:
        write_json(root/stage/"book_index.json",[row for row in result if row["stage"]==stage])
    ledger_index(root,result)
    write_json(root/"audit/accounts.json",{"status":"COMPLETE","actual_main_books":len(result),"legacy_accounts_reused":0,
               "scopes":trained["scopes"],"key_prefix":BOOK_KEY_PREFIX,"calendar_cagr":True})


def seed_sensitivity(project,root,eligible,workers,resume):
    global ROOT,RESUME,SCORES
    if not eligible:
        write_json(root/"audit/seed_account_sensitivity.json",{"status":"NOT_TRIGGERED","reason":"No economic candidate passed both phases","books":0})
        return
    ROOT,RESUME=root,resume
    if MARKET is None:
        market_prep(project,root)
    SCORES={}
    tasks=[]
    for code in [E0,*eligible]:
        for seed in SEEDS:
            tag=f"{code}__seed{seed}"
            f=root/"private/models"/code/f"seed{seed}"
            predicted=pd.read_parquet(f/"predictions.parquet",columns=["signal_date","instrument_id","score"])
            SCORES[tag]=predicted
            tasks.extend((stage,S0,tag,f"{E0}__seed{seed}") for stage in STAGES)
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("fork")) as ex:
        results=list(ex.map(_execute,tasks))
    rows=pd.DataFrame([{k:v for k,v in row.items() if k!="books"} for row in results])
    pivot=rows.set_index(["stage","experiment"])
    rows["delta_sharpe"]=rows.apply(lambda r:r["sharpe"]-pivot.loc[(r["stage"],r["primary_comparator_id"]),"sharpe"],axis=1)
    rows["delta_return"]=rows.apply(lambda r:r["total_return"]-pivot.loc[(r["stage"],r["primary_comparator_id"]),"total_return"],axis=1)
    rows.to_csv(root/"audit/seed_account_sensitivity.csv",index=False)
    write_json(root/"audit/seed_account_sensitivity.json",{"status":"COMPLETE","books":len(results),"candidates":eligible})
