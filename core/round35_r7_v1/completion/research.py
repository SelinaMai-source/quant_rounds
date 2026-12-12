"""Frozen qualification. Discovery never imports this module."""
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from coalpha.factor import Factor, Sandbox
from coalpha.routing import mask_missing
from coalpha.state import file_hash, freeze, lock
from core.round27.io import write_json, write_text
from core.round30_r7_v1.baseline import read
from core.round30_r7_v1.contract import COSTS, digest
from core.round35_r7_v1 import router
from core.round35_r7_v1.contract import E0, E1, EXTENSION, FREQUENCIES, PILOT, REVIEW, S0, SELECTION, STAGES

from . import ledger_runs as ledger
from .preparation import CONTROLS, materialize

RISKS = ("fixed", "top2")


def bootstrap(diff, block, draws):
    z = np.asarray(diff, dtype=float)
    if len(z) < 2*block or not np.isfinite(z).all():
        return {"low": None, "high": None, "p": 1., "n": len(z), "blocks": len(z)//block}
    parts = len(z)//block
    end = len(z)%block
    prefix = np.r_[0., z.cumsum()]
    full = prefix[block:] - prefix[:-block]
    rem = prefix[end:] - prefix[:-end] if end else np.zeros(len(z)+1)
    rng=np.random.default_rng(35)
    sample=[]
    for start in range(0,draws,4000):
        index = rng.integers(0,len(z)-block+1,(min(draws-start,4000),parts+1))
        total = full[index[:,:parts]].sum(axis=1)+rem[index[:,-1]]
        sample.extend(total / len(z))
    reps = np.array(sample)
    low,high = np.quantile(reps,[.025,.975])
    mu=float(z.mean())
    p = (1+int(np.count_nonzero(reps-mu >= mu)))/(draws+1)
    return {"low":float(low), "high":float(high), "p":p,"n":len(z),"blocks":len(z)//block}


def holm(values):
    p = np.asarray(values)
    if not len(p):
        return []
    order = np.argsort(p, kind="stable")
    result=np.empty(len(p))
    result[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return result.tolist()


def reserve(legacy, campaign, batch, candidates):
    folder = legacy / "private/completion_v2_alpha"
    key = digest([campaign,batch])
    with lock(folder/"registry.lock"):
        every = [read(x) for x in folder.glob("allocation-*.json")]
        existing = next((item for item in every if item["run_key"]==key),None)
        if existing is not None:
            if existing["candidates"] != candidates:
                raise ValueError("Frozen candidates differ from their global test allocation")
            return existing
        n=max((x["index"] for x in every),default=0)+1
        item={"index":n,"alpha":.05/(n*(n+1)),"run_key":key,"candidates":candidates,
              "family":"all frozen candidates, two windows, two risk paths, static and predeclared controls"}
        freeze(folder/f"allocation-{n:06d}.json",item)
        return item


def _control_top(root, stage, risk="fixed"):
    return max(ledger.endnav(root,stage,c) for c in ledger.control_codes(risk))


def _matches(a,b):
    group=a.merge(b,on="date",validate="one_to_one",suffixes=("", "_other")).dropna()
    if len(group)<120:
        return None
    c=group.value.corr(group.value_other,method="spearman")
    return float(c) if np.isfinite(c) else None


def _rank(row):
    return (-min(x["bucket_gap"] for x in row["development"]),row["id"])


def _books_for(replay, features, stage, bounds):
    p={}
    logs={}
    for key,val in features.items():
        code=ledger.identity("G2",key,"monthly","fixed")
        p[code],logs[key]=replay.routed(key,val,"monthly",bounds[0],"fixed",edge_floor=0)
    if p:
        for start in range(0,len(p),6):
            records=dict(list(p.items())[start:start+6])
            replay.books({stage:bounds}, records)
    return logs


def development(legacy, root, b, workers, *, partial=False):
    out=root/"private/discovery"
    if partial:
        rows=[read(p) for p in sorted((out/"trials").glob(f"b{b:05d}-*.json"))]
        snapshot=digest([r["id"] for r in rows])[:12]
        output=root/f"private/preliminary_development_{b:05d}_{snapshot}.json"
    else:
        close=read(out/"batches"/f"{b:05d}.json")
        rows=[read(out/"trials"/f"{item}.json") for item in close["trials"]]
        output=root/"private/frozen"/f"{b:05d}.json"
    if output.is_file():
        return read(output)
    panel=root/"private/development"
    state=pd.read_parquet(panel/"state.parquet")
    target=pd.read_parquet(panel/"target.parquet")
    if state.date.max()>pd.Timestamp("2021-12-31"):
        raise ValueError("Development snapshot includes confirmation dates")
    replay=router.Replay(root,state,target,workers,True)
    ledger.build_controls(replay,legacy,pilot=True)
    potential=[x for x in rows if x["status"]=="NUMERIC_PIT_VALID" and
               len(x.get("development",[]))==2 and all(r["pass"] for r in x["development"])]
    seen={}
    previous=[read(f) for f in sorted((root/"private/frozen").glob("[0-9]*.json"))]
    for batch in previous:
        for row in batch["frozen"]:
            key=row["id"]
            file=out/"values"/f"{key}.parquet"
            seen[key]=pd.read_parquet(file)
    for field in CONTROLS:
        seen[f"control_{field}"]=state[["date",field]].rename(columns={field:"value"})
    old=legacy/"private/generation"/f"{ledger.LEGACY_FACTOR}-development.parquet"
    seen[ledger.LEGACY_FACTOR]=pd.read_parquet(old)
    decision=[]
    selected={}
    signatures={}
    for row in sorted(potential,key=_rank):
        key=row["id"]
        value=out/"values"/f"{key}.parquet"
        if file_hash(value)!=row["values_sha256"]:
            raise ValueError("Frozen development series hash mismatch")
        vals=pd.read_parquet(value)
        peers={k:rho for k,p in seen.items() if (rho:=_matches(vals,p)) is not None and abs(rho)>=.9}
        if peers:
            decision.append({"id":key,"status":"DUPLICATE","cluster_members":peers})
            continue
        _,l=replay.routed(key,vals,"monthly",PILOT[0],"fixed",edge_floor=0)
        r=l.loc[l.entry_date.between(*PILOT)]
        checks=r.loc[r.scheduled]
        e1=r.expert_id.eq(E1)
        counts={"checks":len(checks),"hits":int(checks.state_hit.eq(True).sum()),
                "e1_checks":int(checks.expert_id.eq(E1).sum()),"e1_dates":int(e1.sum()),
                "actual_switches":int(r.actual_switch.sum())}
        if not e1.any():
            status="EDGE_GATE_BLOCKED" if counts["hits"] else "STATE_NOT_TRIGGERED"
            decision.append({"id":key,"status":status,**counts})
            continue
        route=digest(r.loc[e1,"signal_date"].astype(str).to_list())
        if route in signatures:
            decision.append({"id":key,"status":"DUPLICATE","route_matches":signatures[route],**counts})
            continue
        signatures[route]=key
        selected[key]=vals
        seen[key]=vals
        decision.append({"id":key,"status":"NATIVE_PILOT_PENDING",**counts})
    logs=_books_for(replay,selected,"v2_dev_pilot",PILOT)
    thresholds=_control_top(root,"v2_dev_pilot")
    bykey={x["id"]:x for x in potential}
    status_bykey={x["id"]:x for x in decision}
    frozen=[]
    for key in selected:
        code=ledger.identity("G2",key,"monthly","fixed")
        delta=ledger.endnav(root,"v2_dev_pilot",code)-thresholds
        change=ledger.changes(root,"v2_dev_pilot",code,"STATIC_E0__FIXED",S0,PILOT)
        new="DEV_QUALIFIED" if delta>0 and change["filled_changed_dates"] else (
            "NO_CHANGED_TRADES" if not change["filled_changed_dates"] else "NO_NET_INCREMENT")
        status_bykey[key].update(change|{"status":new,"delta_vs_best":delta})
        if new=="DEV_QUALIFIED":
            frozen.append(bykey[key]|{"dev_native":status_bykey[key]})
    measured={x["id"] for x in decision}
    for row in rows:
        if row["id"] not in measured:
            decision.append({"id":row["id"],"status":row["status"] if row["status"]!="NUMERIC_PIT_VALID"
                             else "NO_DISCRIMINATION"})
    for key, log in logs.items():
        write_text(root/f"private/dev_decisions/{key}.csv", log.to_csv(index=False))
    memo={"batch":b,"decisions":decision,"frozen":frozen,"preliminary":partial,"input_snapshot":"development-only",
          "protocol_sha256":file_hash(root/"preregistration.json")}
    freeze(output,memo)
    label="preliminary" if partial else "development"
    write_text(root/f"{label}_trials_{b:05d}.csv",pd.DataFrame(decision).to_csv(index=False))
    return memo


def _coverage(values,scope,state,candidate):
    dates=state.date
    x=values.set_index("date").value.reindex(dates)
    d=pd.Series(dates.to_numpy(),index=dates)
    return float(x.loc[d.between(*scope)].notna().mean())


def _feature(root, credentials, state, candidate):
    spec=Factor.from_dict(candidate["definition"])
    if spec.ast_hash!=candidate["ast_hash"]:
        raise ValueError("Frozen formula AST changed")
    obj=state[["date",*spec.fields]]
    v=mask_missing(spec,obj,Sandbox(credentials).compute(spec,obj))
    file=root/"private/discovery/values"/f"{candidate['id']}.parquet"
    if file_hash(file)!=candidate["values_sha256"]:
        raise ValueError("Frozen development values hash changed")
    dev=pd.read_parquet(file).set_index("date").value
    if not np.allclose(v.set_index("date").value.reindex(dev.index),dev,equal_nan=True,rtol=1e-8,atol=1e-10):
        raise ValueError("Confirmation inputs changed the dated development prefix")
    return v


def _monthly_evidence(root, stage, case, control, bounds):
    a,b=(ledger.nav(root,stage,x,S0).set_index("trade_date").daily_return for x in (case,control))
    d=(np.log1p(a)-np.log1p(b)).loc[bounds[0]:bounds[1]]
    return d.groupby(d.index.to_period("M")).sum()


def _audit_matrix(replay, key, feature, allocation, tests, all_rows):
    root=replay.root
    start=SELECTION
    decision,_=ledger.replay_feature(replay,key,feature,scale=start,stages=STAGES,frequencies=FREQUENCIES,
                                  risks=RISKS,fees=tuple(COSTS),mode="G2")
    assert len(decision)==10
    for code,log in decision.items():
        write_text(root/f"private/confirmation_decisions/{code}.csv",log.to_csv(index=False))
    flags=set()
    paths=set()
    monthly_paths=[]
    by_metric={}
    for code,log in decision.items():
        risk=code.split("__")[-2].lower()
        month="__monthly__" in code
        controls=ledger.control_codes(risk)
        for stage,scope in STAGES.items():
            for fee in COSTS:
                plain=ledger.account_metrics(root,stage,code,fee,scope)
                path=ledger.receipt(root,stage,code,fee)
                meta=read(path/"summary.json")
                path_id=digest([stage,fee,*[meta["books"][o]["sha256"] for o in (
                    "orders.parquet","trades.parquet","cashflows.parquet","terminal.parquet")]])
                paths.add(path_id)
                checks=log.loc[log.entry_date.between(*scope)]
                all_rows.append(plain|{"candidate":key,"mode":"G2","risk":risk,"matrix_id":ledger.track_ids(stage,fee,code),
                       "trajectory_hash":path_id,"checks":int(checks.scheduled.sum()),
                       "e1_dates":int(checks.expert_id.eq(E1).sum()),"actual_switches":int(checks.actual_switch.sum())})
                if not month:
                    continue
                monthly_paths.append(path_id)
                for comp in controls[:2]:
                    base=ledger.account_metrics(root,stage,comp,fee,scope)
                    if plain["terminal_nav"]<=base["terminal_nav"]:
                        flags.add("NO_NET_INCREMENT" if fee==S0 else "COST_FRAGILE")
                    if fee==S0 and comp.startswith("STATIC_E0") and plain["max_drawdown"]<base["max_drawdown"]-.02:
                        flags.add("DRAWDOWN_LIMIT")
            bounds=REVIEW if stage==next(iter(STAGES)) else EXTENSION
            pm=_monthly_evidence(root,stage,code,controls[0],bounds)
            for comp in controls:
                pair,diff=ledger.account_metrics(root,stage,code,S0,bounds,comparator=comp)
                comp_pm=_monthly_evidence(root,stage,code,comp,bounds)
                if comp.startswith("STATIC"):
                    if pair["filled_changed_dates"]<20:
                        flags.add("NO_CHANGED_TRADES")
                    if pair["relative_return"]<=0:
                        flags.add("NO_NET_INCREMENT")
                    pos=comp_pm[comp_pm.gt(0)]
                    if not len(pos) or pos.max()/pos.sum()>.50:
                        flags.add("MONTH_CONCENTRATION")
                    by_metric.setdefault((risk,comp),[]).append(comp_pm)
                tests.append({"id":key,"batch":allocation["index"],"risk":risk,"comparison":pair,
                              "daily_delta":diff})
    for p in by_metric.values():
        combined=pd.concat(p)
        if combined.sum()-max(0,combined.max())<=0:
            flags.add("MONTH_CONCENTRATION")
    matrix_count=sum(x["candidate"]==key for x in all_rows)
    assert matrix_count==80
    return {"id":key,"status":"FULL_MATRIX_COMPLETED","accounts":matrix_count,
            "unique_trade_trajectories":len(paths),"monthly_trajectory_hash":digest(monthly_paths),
            "economic_flags":sorted(flags)}


def confirmation(legacy,root,credentials,b,workers):
    frozen=read(root/"private/frozen"/f"{b:05d}.json")
    batch=frozen["frozen"]
    file=root/f"private/confirmation_records/{b:05d}.json"
    if file.is_file():
        return read(file)
    allocation=reserve(legacy,root.name,b,[r["id"] for r in batch])
    freeze(root/f"alpha_batch_{b:05d}.json",allocation)
    if not batch:
        data={"batch":b,"accepted":[],"candidates":[],"logical_accounts":0,"tested_family_size":0}
        freeze(file,data)
        return data
    panel=materialize(legacy,root,development=False)
    state=pd.read_parquet(panel/"state.parquet")
    target=pd.read_parquet(panel/"target.parquet")
    replay=router.Replay(root,state,target,workers,True)
    ledger.build_controls(replay,legacy,selection=True)
    full={}; candidates=[]
    for row in batch:
        try:
            value=_feature(root,credentials,state,row)
        except (ValueError,KeyError,AssertionError) as exc:
            candidates.append({"id":row["id"],"status":"REJECTED","reason":"PIT_PREFIX_FAILED"})
            continue
        fractions={str(start):_coverage(value,(start,end),state,row) for start,end in [PILOT,SELECTION,REVIEW,EXTENSION]}
        if min(fractions.values())<.90:
            candidates.append({"id":row["id"],"status":"MISSING_STATE","coverage":fractions})
            continue
        full[row["id"]]=value
    _books_for(replay,full,"v2_selection",SELECTION)
    best=_control_top(root,"v2_selection")
    eligible={}
    for key,value in full.items():
        terminal=ledger.endnav(root,"v2_selection",ledger.identity("G2",key,"monthly","fixed"))
        if terminal>best:
            eligible[key]=value
        else:
            candidates.append({"id":key,"status":"NO_NET_INCREMENT","selection_terminal":terminal,"selection_best":best})
    tests=[]; matrix=[]
    if eligible:
        ledger.build_controls(replay,legacy)
        for key,val in eligible.items():
            record=_audit_matrix(replay,key,val,allocation,tests,matrix)
            candidates.append(record|{"selection_status":"SELECTION_PASSED"})
    prospective=len(batch)*len(RISKS)*2*len(ledger.control_codes("fixed"))
    resolution=int(np.ceil(prospective / allocation["alpha"]))
    draws=max(10000,resolution)
    rows=[]
    for item in tests:
        d=item["daily_delta"]
        primary=bootstrap(d,20,draws)
        sensitivity=bootstrap(d,40,draws)
        rows.append({"id":item["id"],"risk":item["risk"],**item["comparison"],
                     **primary,"block40":sensitivity,"draws":draws})
    adjusted=holm([x["p"] for x in rows]+[1.]*(prospective-len(rows)))
    for row,adj in zip(rows,adjusted):
        row["holm_p"]=adj
    accepted=[]
    qualified_path=legacy/"private/completion_v2_alpha"
    qualified_path.mkdir(parents=True,exist_ok=True)
    # Hold a common lock across campaigns while claiming a previously unused native trajectory.
    with lock(qualified_path/"qualification.lock"):
        for row in candidates:
            if row["status"]!="FULL_MATRIX_COMPLETED":
                continue
            selected=[x for x in rows if x["id"]==row["id"]]
            success=(not row["economic_flags"] and len(selected)==len(RISKS)*2*len(ledger.control_codes("fixed"))
                     and all(x["holm_p"] < allocation["alpha"] and x["low"] is not None and x["low"]>0 for x in selected))
            if success:
                claim={"campaign":root.name,"batch":b,"candidate":row["id"]}
                receipt=qualified_path/f"trajectory-{row['monthly_trajectory_hash']}.json"
                if receipt.is_file() and read(receipt)!=claim:
                    row["status"]="DUPLICATE"
                    row["economic_flags"].append("IDENTICAL_MONTHLY_NATIVE_TRAJECTORY")
                    continue
                freeze(receipt,claim)
                row["status"]="RESEARCH_QUALIFIED"
                accepted.append(row["id"])
            elif not row["economic_flags"]:
                row["economic_flags"].append("INSUFFICIENT_EVIDENCE")
    write_text(root/f"confirmation_matrix_{b:05d}.csv",pd.DataFrame(matrix).to_csv(index=False))
    write_text(root/f"confirmation_tests_{b:05d}.csv",pd.DataFrame(rows).to_csv(index=False))
    data={"batch":b,"accepted":accepted,"candidates":candidates,
          "logical_accounts":len(matrix),"tested_family_size":prospective}
    freeze(file,data)
    return data
