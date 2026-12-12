"""Independent risk grid and native accounting reconciliation."""
from pathlib import Path

import numpy as np
import pandas as pd

from core.round27.io import write_json, write_text
from core.round30_r7_v1.baseline import apply_state, read
from core.round30_r7_v1.contract import COSTS, digest
from core.round34_r7_v1 import accounts
from core.round35_r7_v1.contract import E0, E1, S0, STAGES, ablations
from core.round35_r7_v1.experts import run_books
from core.stock_readonly import sha256_file

from . import ledger_runs as ledger

GRID={
    "RISK_E0_ORIGINAL": None,
    "RISK_E0_DATES_HALF": .5,
    "RISK_ALL_DATES_HALF": .5,
    "RISK_ALL_DATES_ONE": 1.,
}
SOURCE_CODES={"RISK_ALL_DATES_HALF":"R32_DIAG_CONST_HALF","RISK_ALL_DATES_ONE":"R31_DIAG_E0_NO_CLEAN_RISK"}


def _orders(book):
    x=pd.read_parquet(book/"orders.parquet")
    return x.loc[x.side.eq("buy") & x.execution_date.notna()].copy()


def _scalars(book):
    nav=pd.read_parquet(book/"nav.parquet").set_index("trade_date")
    trades=pd.read_parquet(book/"trades.parquet")
    holding=pd.read_parquet(book/"positions.parquet")
    costs=pd.read_parquet(book/"costs.parquet")
    orders=_orders(book)
    index=nav.index
    d=pd.DataFrame(index=index)
    d["nav_change"]=nav.total_asset.diff().fillna(nav.total_asset.iloc[0]-300000)
    d["realized"]=trades.groupby("actual_exit_date").net_pnl.sum().reindex(index,fill_value=0)
    mark=holding.groupby("trade_date").unrealized_pnl.sum().reindex(index,fill_value=0)
    d["unrealized_change"]=mark.diff().fillna(mark.iloc[0])
    d["cash"]=nav.cash
    d["market_value"]=nav.market_value
    d["costs"]=costs[["commission","transfer_fee","stamp_tax","slippage_cost"]].fillna(0).sum(axis=1).groupby(
        costs.trade_date).sum().reindex(index,fill_value=0)
    d["rejects"]=orders.status.eq("REJECTED").groupby(orders.execution_date).sum().reindex(index,fill_value=0)
    d["fills"]=orders.status.eq("FILLED").groupby(orders.execution_date).sum().reindex(index,fill_value=0)
    d["pnl_residual"]=d.nav_change-d.realized-d.unrealized_change
    assert abs(d.pnl_residual.sum())<1e-4
    return d


def attribution(a,b,code,stage):
    one,two=_scalars(a),_scalars(b)
    assert one.index.equals(two.index)
    daily=one-two
    orders=[]
    for path in (a,b):
        t=_orders(path)
        g=t.loc[t.status.eq("FILLED")]
        shape=g[["execution_date","instrument_id","quantity"]].copy()
        shape["lot"]=list(zip(shape.instrument_id,shape.quantity,strict=True))
        orders.append(shape.groupby("execution_date").lot.agg(lambda x: tuple(sorted(x))))
    x,y=[k.reindex(daily.index).fillna("") for k in orders]
    daily["filled_lots_changed"]=x.ne(y).astype(int)
    to=pd.read_parquet(a/"trades.parquet")
    fr=pd.read_parquet(b/"trades.parquet")
    key=["signal_date","instrument_id"]
    lots=to[key+["net_pnl","actual_exit_date","initial_quantity"]].merge(
        fr[key+["net_pnl","actual_exit_date","initial_quantity"]],on=key,how="outer",
        suffixes=("_a","_b"),indicator=True,validate="one_to_one")
    rows=[]
    for names,kind in [("M","M"),("Y","Y")]:
        grouped=daily.groupby(daily.index.to_period(kind))
        for name,block in grouped:
            scope=str(name)
            delta=block.sum().to_dict()
            t=lots.loc[(lots.actual_exit_date_a.dt.to_period(kind).astype(str)==scope) |
                       (lots.actual_exit_date_b.dt.to_period(kind).astype(str)==scope)]
            trade_dates=t.actual_exit_date_a.fillna(t.actual_exit_date_b).dt.to_period(kind).astype(str)
            only_a=t["_merge"].eq("left_only") & trade_dates.eq(scope)
            only_b=t["_merge"].eq("right_only") & trade_dates.eq(scope)
            a_local=t.net_pnl_a.where(t.actual_exit_date_a.dt.to_period(kind).astype(str).eq(scope),0).fillna(0)
            b_local=t.net_pnl_b.where(t.actual_exit_date_b.dt.to_period(kind).astype(str).eq(scope),0).fillna(0)
            same=t["_merge"].eq("both")
            qty=same & t.initial_quantity_a.ne(t.initial_quantity_b)
            breakdown={"new_positions_net":float(a_local[only_a].sum()),"removed_positions_net":float(-b_local[only_b].sum()),
                       "common_qty_changed_net":float((a_local-b_local)[qty].sum()),
                       "common_same_qty_net":float((a_local-b_local)[same&~qty].sum())}
            breakdown["trade_attribution_residual"]=float(delta["realized"]-sum(breakdown.values()))
            if abs(breakdown["trade_attribution_residual"])>1e-5 or abs(delta["pnl_residual"])>1e-5:
                raise AssertionError("Monthly attribution did not reconcile")
            rows.append({"stage":stage,"case":code,"period_type":names,"period":scope,
                        "sessions":len(block),"mean_cash_delta":block.cash.mean(),
                        "mean_market_value_delta":block.market_value.mean(),
                        **{k:float(v) for k,v in delta.items() if k not in ("cash","market_value")},**breakdown})
    return rows


def risk(legacy,root,workers):
    market=legacy/"private/strategies"/E0
    alpha=pd.read_parquet(market/"pre_risk_fused.parquet")
    paths=pd.read_parquet(market/"daily_risk.parquet")
    radius=paths.set_index("signal_date").allocation_multiplier
    version=read(legacy/"audit/inherited_data.json")["data_version"]
    original=read(legacy/"audit/baseline_signal_manifest.json")
    round33=legacy.parent/"round33_r7_v1"
    same=read(round33/"audit/inherited_data.json")["data_version"]==version
    plans={}; meta={}; refs=[]; schedule={stage:{fee:[] for fee in COSTS} for stage in STAGES}
    for code,amount in GRID.items():
        s=paths[["signal_date","allocation_multiplier"]].copy()
        if amount is not None:
            s["allocation_multiplier"] = np.where(s.allocation_multiplier.gt(0),amount,0.) if "_E0_DATES_" in code else amount
        signals=apply_state(alpha,s).sort_values(["signal_date","score","instrument_id"],ascending=[True,False,True]).reset_index(drop=True)
        plans[code]=(signals,original|{"risk_policy":code})
        meta[code]=s.set_index("signal_date").allocation_multiplier
        for st in STAGES:
            for fee in COSTS:
                if code=="RISK_E0_ORIGINAL":
                    ledger.static(root,st,code,fee,legacy,st,E0)
                    refs.append({"stage":st,"code":code,"fee":fee,"source":"verified original"})
                    continue
                source=SOURCE_CODES.get(code)
                path=round33/"private/strategies"/str(source)/"signals.parquet"
                if same and source and path.is_file() and ledger.receipt(round33,st,source,fee).is_dir():
                    p=pd.read_parquet(path)
                    if list(p.columns)==list(signals.columns) and p.reset_index(drop=True).equals(signals):
                        ledger.static(root,st,code,fee,round33,st,source)
                        refs.append({"stage":st,"code":code,"fee":fee,"source":"Round33 identical signals and data"})
                        continue
                schedule[st][fee].append(code)
    if any(s for x in schedule.values() for s in x.values()):
        run_books(root,STAGES,plans,schedule,workers,True)
    summaries=[]; periods=[]
    opportunities=pd.read_parquet(legacy/"private/matured_pairs.parquet")
    for stage,bounds in STAGES.items():
        for code in GRID:
            for fee in COSTS:
                book=ledger.receipt(root,stage,code,fee)
                scalar=_scalars(book)
                s=meta[code]
                frame=opportunities.loc[opportunities.entry_date.between(*bounds)].copy()
                frame["multiplier"]=frame.signal_date.map(s)
                frame["e0_gate_closed"]=frame.signal_date.map(radius).eq(0)
                x=ledger.account_metrics(root,stage,code,fee,bounds)
                summaries.append(x|{"prior_archive_reused":book.is_symlink(),
                     "participation_dates":int(frame.multiplier.gt(0).sum()),
                     "risk_gate_closed":int(frame.e0_gate_closed.sum()),"forecasted_entries":len(frame)})
                for kind in ("M","Y"):
                    for name,sub in scalar.groupby(scalar.index.to_period(kind)):
                        part=frame.loc[frame.entry_date.dt.to_period(kind).eq(name)]
                        periods.append({"stage":stage,"case":code,"fee":fee,"period_type":kind,"period":str(name),
                            "original_gate_closed":int(part.e0_gate_closed.sum()),
                            "active":int(part.multiplier.gt(0).sum()),"multiplier_mean":part.multiplier.mean(),
                            "original_normalized_paired_edge":part.edge.mean(),
                            "mean_cash":sub.cash.mean(),"mean_exposure_cny":sub.market_value.mean(),
                            **{k:v for k,v in sub.sum().items() if k not in ("cash","market_value")}})
    out=root/"private/isolated_reports"
    write_text(out/"risk_accounts.csv",pd.DataFrame(summaries).to_csv(index=False))
    write_text(out/"risk_by_period.csv",pd.DataFrame(periods).to_csv(index=False))
    write_json(out/"risk_reuse.json",refs)


def ablations_by_period(legacy,root):
    rows=[]
    for stage in STAGES:
        ref=ledger.receipt(legacy,stage,E0,S0)
        for code,_,_ in ablations():
            rows+=attribution(ledger.receipt(legacy,stage,code,S0),ref,code,stage)
    table=pd.DataFrame(rows)
    out=root/"private/isolated_reports"
    write_text(out/"ablations_attribution_by_period.csv",table.to_csv(index=False))
    write_text(out/"risk_focus_2026.csv",table.loc[table.period.isin(["2026-05","2026-10","2026-11"])].to_csv(index=False))


def controls_by_period(root):
    out=root/"private/isolated_reports"
    rows=[]
    controls=pd.read_csv(out/"g2_controls.csv")
    for x in controls.itertuples(index=False):
        if x.code.startswith("STATIC_E0__"):
            continue
        risk=x.code.split("__")[-2] if x.code.startswith("G2__") else x.code.split("__")[-1]
        path=ledger.receipt(root,x.stage,x.code,x.fee)
        base=ledger.receipt(root,x.stage,"STATIC_E0__"+risk,x.fee)
        rows.extend(row|{"fee":x.fee,"comparator":"STATIC_E0__"+risk} for row in
                    attribution(path,base,x.code,x.stage))
    write_text(out/"controls_attribution_by_period.csv",pd.DataFrame(rows).to_csv(index=False))
