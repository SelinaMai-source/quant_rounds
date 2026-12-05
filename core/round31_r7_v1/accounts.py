"""Build each Round31 signal path and call the existing native R7 account runner."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

import numpy as np
import pandas as pd

from core.round27.io import write_json, write_parquet
from core.round28_1.shared import ledger_index
from core.round30_r7_v1 import accounts as runner
from core.round30_r7_v1.baseline import KEYS, SIG, fuse, order, read, scale, verify_hash
from core.round7.risk import auction_and_style
from core.stock_readonly import sha256_file

from .contract import COSTS,E0,FEATURES,MATRIX,NO_RISK,PRIOR_E0,S0,STAGES,digest


def score05(alpha,factor,field):
    a=alpha.merge(factor[KEYS+[field]].rename(columns={"trade_date":"signal_date"}),on=SIG,how="left",validate="one_to_one")
    v=a[field].where(np.isfinite(a[field]))
    g=v.groupby(a["signal_date"])
    n=g.transform("count")
    ranked=g.rank(method="average")
    valid=n.ge(5)&g.transform("nunique").gt(1)&v.notna()
    a["score"]=a["score"]+(.05*((ranked-.5)/n-.5)).where(valid,0)
    return order(a[SIG+["score"]])


def no_risk(alpha):
    return alpha.assign(allocation_multiplier=1.0)


def prepare_signals(project,root,codes):
    inherited=read(root/"audit/inherited_data.json")
    bank={}
    five,ten=tuple(pd.read_parquet(root/f"private/scopes/{h}_base.parquet") for h in ("five","ten"))
    risk=pd.read_parquet(root/"data/risk_panel.parquet")
    context=pd.read_parquet(root/"data/context.parquet")
    gaps=risk[SIG+["d1_open_gap"]]
    shared=auction_and_style(risk)
    e0=fuse(five,ten,gaps)
    prior=project/"result/round30_r7_v1"
    path=prior/"private/strategies"/PRIOR_E0/"pre_risk_fused.parquet"
    verify_hash(path,inherited["prior_baseline_chain"]["fused_sha256"])
    pd.testing.assert_frame_equal(e0,pd.read_parquet(path),check_exact=True)
    meta={}
    for code in codes:
        alpha=e0
        model=[inherited["baseline_scopes"][f"{h}_base.parquet"] for h in ("five","ten")]
        factor_meta=None
        if code in MATRIX and code!=E0:
            fid,method=MATRIX[code]
            factor_meta=read(root/"audit"/f"factor_{fid}.json")
            factor=root/"factors"/f"{fid}.parquet"
            verify_hash(factor,factor_meta["sha256"])
            if method=="FIVE_ADD":
                trained=read(root/"audit"/f"fit_{fid}.json")
                p=root/"private/scopes"/f"five_{fid}.parquet"
                verify_hash(p,trained["scope_sha256"])
                alpha=fuse(pd.read_parquet(p),ten,gaps)
                model[0]=trained["model_identity"]
            else:
                bank[fid]=bank.get(fid) if fid in bank else pd.read_parquet(factor)
                alpha=score05(e0,bank[fid],FEATURES[fid])
        s,state,rules=scale(alpha,context,shared)
        if code==NO_RISK:
            s=no_risk(alpha)
            state=state.assign(allocation_multiplier=1.0)
        if code==E0:
            verify_hash(prior/"private/strategies"/PRIOR_E0/"daily_risk.parquet",inherited["prior_baseline_chain"]["risk_state_sha256"])
            pd.testing.assert_frame_equal(state,pd.read_parquet(prior/"private/strategies"/PRIOR_E0/"daily_risk.parquet"),check_exact=True)
        dest=root/"private/strategies"/code
        for name,frame in [("pre_risk_fused",alpha),("daily_risk",state),("signals",s)]:
            write_parquet(dest/f"{name}.parquet",frame)
        ident={"data_version":digest([inherited["data_version"],factor_meta["sha256"] if factor_meta else None]),
               "model_identity":digest(model),"risk_state_sha256":sha256_file(dest/"daily_risk.parquet"),
               "modifier":"unit multiplier from full pre-risk surface" if code==NO_RISK else "frozen clean_risk"}
        runner.SIGNALS[code]=s
        runner.IDENTITIES[code]=ident
        meta[code]={**ident,"rules":rules,"alpha_rows":len(alpha),"active_rows":len(s)}
    write_json(root/"audit/execution_chains.json",meta)


def run(project,root,codes,fees,workers,resume):
    runner.ROOT=root
    runner.RESUME=resume
    inherited=read(root/"audit/inherited_data.json")
    prepare_signals(project,root,codes)
    if runner.MARKET is None:
        runner.setup_market(root,inherited)
    jobs=[(st,fee,x) for fee in fees for x in codes if x!=NO_RISK or fee==S0 for st in STAGES]
    with ProcessPoolExecutor(workers,mp_context=get_context("fork")) as pool:
        done=list(pool.map(partial(runner._book,baseline=E0),jobs))
    for r,reused in done:
        r.update({"cost_scenario":r["fee"],"data_hash":r["data_version"],"model_hash":r["model_identity"],
                  "engine_hash":read(root/"baseline_identity.json")["engine_sha256"]})
        write_json(root/r["stage"]/"books"/r["fee"]/r["experiment"]/"summary.json",r)
    return len(done),sum(c for _,c in done)


def parity(project,root):
    old=project/"result/round30_r7_v1"
    figures={}
    for stage in STAGES:
        a=old/stage/"books"/S0/PRIOR_E0
        b=root/stage/"books"/S0/E0
        registered=read(old/stage/"book_index.json")
        proof=next(x for x in registered if x["fee"]==S0 and x["experiment"]==PRIOR_E0)
        for name,item in proof["books"].items():
            verify_hash(a/name,item["sha256"])
            pd.testing.assert_frame_equal(pd.read_parquet(a/name),pd.read_parquet(b/name),check_exact=True)
        rows=read(b/"summary.json")
        figures[stage]={"status":"EXACT","old":proof["terminal_nav"],"new":rows["terminal_nav"],
                        "all_native_ledgers_compared":len(proof["books"])}
    write_json(root/"audit/baseline_replay.json",figures)


def finalize(root,status):
    slots=[]
    stored=[]
    for st in STAGES:
        books=[]
        for x in (*MATRIX,NO_RISK):
            for fee in (list(COSTS) if x!=NO_RISK else [S0]):
                p=root/st/"books"/fee/x/"summary.json"
                if p.exists():
                    r=read(p)
                    if not runner.verify_identity(r,p.parent):
                        raise AssertionError("Account ledger hash changed")
                    books.append(r)
                stat="COMPLETE" if p.exists() else status.get(x,"NOT_RUN")
                slots.append({"stage":st,"cost_scenario":fee,"experiment_id":x,"status":stat})
        write_json(root/st/"book_index.json",books)
        stored.extend(books)
    ledger_index(root,stored)
    pd.DataFrame(slots).to_csv(root/"audit/account_completion.csv",index=False)
    write_json(root/"audit/account_completion.json",{"defined":len(slots),"completed":len(stored),"direct_engine_books":len(stored),
            "diagnostic_books":sum(r["experiment"]==NO_RISK for r in stored),"equivalence_references":0,
            "status_counts":pd.Series([s["status"] for s in slots]).value_counts().to_dict()})
