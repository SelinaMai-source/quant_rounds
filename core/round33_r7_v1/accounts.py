"""Original native R7 account execution and validated archive references."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from hashlib import sha256

import pandas as pd

from core.round27.io import write_json,write_parquet
from core.round28_1.shared import ledger_index
from core.round30_r7_v1 import accounts as native
from core.round30_r7_v1.baseline import SIG,fuse,order,read,scale,verify_hash
from core.round31_r7_v1.accounts import score05
from core.round7.risk import auction_and_style
from core.stock_readonly import sha256_file

from .contract import (BASE,BASELINE_STRATEGY_ID,BINARY,COSTS,E0,FEATURES,FORMAL,HALF,MAIN_REFS,MATRIX,N3,
                       NO_RISK,PRIOR_E0,RESTORE,RESTORE_DAYS,S0,STAGES,digest)
from .inputs import archive_bytes,verified_archive

R30_COMMIT = "701f7b9d4aa4937dad692c5cedd1ef290a847316"
STAGE2 = list(STAGES)[1]


def replace_days(alpha,base,days):
    left = alpha.signal_date.isin(days)
    right = base.signal_date.isin(days)
    cols = SIG
    pd.testing.assert_frame_equal(alpha.loc[left,cols].sort_values(cols).reset_index(drop=True),
                                  base.loc[right,cols].sort_values(cols).reset_index(drop=True),check_exact=True)
    return order(pd.concat([alpha.loc[~left],base.loc[right]],ignore_index=True))


def signals(project,root,codes):
    inherited = read(root/"audit/inherited_data.json")
    prior = project/"result/round31_r7_v1"
    old_chain = read(prior/"audit/execution_chains.json")[PRIOR_E0]
    base_five,base_ten = (pd.read_parquet(root/f"private/scopes/{head}_base.parquet") for head in ("five","ten"))
    risk = pd.read_parquet(root/"data/risk_panel.parquet")
    context = pd.read_parquet(root/"data/context.parquet")
    gaps = risk[SIG+["d1_open_gap"]]
    shared = auction_and_style(risk)
    pre = fuse(base_five,base_ten,gaps)
    base_signal,base_risk,base_rules = scale(pre,context,shared)
    original = prior/"private/strategies"/PRIOR_E0
    verify_hash(original/"daily_risk.parquet",old_chain["risk_state_sha256"])
    for name,value in (("pre_risk_fused",pre),("daily_risk",base_risk),("signals",base_signal)):
        pd.testing.assert_frame_equal(value,pd.read_parquet(original/f"{name}.parquet"),check_exact=True)
    meta = {}
    for code in codes:
        alpha = pre
        model = [inherited["baseline_scopes"]["five_base.parquet"],inherited["baseline_scopes"]["ten_base.parquet"]]
        data = inherited["data_version"]
        if code in FORMAL:
            factor,mode = FORMAL[code]
            proof = read(root/"audit"/f"factor_{factor}.json")
            factor_path = root/"factors"/f"{factor}.parquet"
            verify_hash(factor_path,proof["sha256"])
            data = digest([data,proof["sha256"]])
            if mode=="FIVE_ADD":
                fit = read(root/"audit"/f"fit_{factor}.json")
                inp = root/"private/scopes"/f"five_{factor}.parquet"
                verify_hash(inp,fit["scope_sha256"])
                alpha = fuse(pd.read_parquet(inp),base_ten,gaps)
                model[0] = fit["model_identity"]
            else:
                alpha = score05(pre,pd.read_parquet(factor_path),FEATURES[factor])
        elif code==RESTORE:
            info = ref_signal_identity(project,N3)
            alpha = replace_days(pd.read_parquet(info["path"]/"pre_risk_fused.parquet"),pre,
                                 pd.to_datetime(RESTORE_DAYS))
            data = digest([data,info["chain"]["data_version"],RESTORE_DAYS])
            model[0] = info["chain"]["model_identity"]
        s,r,rules = scale(alpha,context,shared)
        if code in (HALF,BINARY):
            r = r.assign(original_multiplier=r.allocation_multiplier)
            r["allocation_multiplier"] = .5 if code==HALF else r.original_multiplier.gt(0).astype(float)
            mult = r.set_index("signal_date")["allocation_multiplier"]
            # The full pre-risk surface retains dates suppressed by clean_risk.
            s = alpha.assign(allocation_multiplier=alpha.signal_date.map(mult))
            if s.allocation_multiplier.isna().any():
                raise AssertionError("Risk diagnostic lost alignment")
            s = s.loc[s.allocation_multiplier.gt(0)].reset_index(drop=True)
        destination = root/"private/strategies"/code
        fields = {}
        for name,f in (("pre_risk_fused",alpha),("daily_risk",r),("signals",s)):
            p = destination/f"{name}.parquet"
            write_parquet(p,f)
            fields[name] = sha256_file(p)
        ident = {"data_version":data,"model_identity":digest(model),"risk_state_sha256":fields["daily_risk"]}
        native.SIGNALS[code] = s
        native.IDENTITIES[code] = ident
        meta[code] = {**ident,"hashes":fields,"risk":rules,"rows":len(s),
                      "policy":"CONST_HALF" if code==HALF else "E0_ON_OFF_ONLY" if code==BINARY else "original"}
    file = root/"audit/execution_chains.json"
    write_json(file,{**(read(file) if file.is_file() else {}),**meta})


def run(project,root,codes,costs,workers,resume):
    native.ROOT,native.RESUME = root,resume
    signals(project,root,codes)
    if native.MARKET is None:
        native.setup_market(root,read(root/"audit/inherited_data.json"))
    tasks = [(stage,fee,c) for stage in STAGES for fee in costs for c in codes
             if ((c not in DIAGNOSTIC_CODES or fee==S0) and (c!=RESTORE or stage==STAGE2))]
    with ProcessPoolExecutor(min(workers,len(tasks)),mp_context=get_context("fork")) as pool:
        rows = list(pool.map(partial(native._book,baseline=E0),tasks))
    print("Native accounts",len(rows),"resumed",sum(x[1] for x in rows),flush=True)


DIAGNOSTIC_CODES = (HALF,BINARY,RESTORE)


def parity(project,root):
    old = project/"result/round31_r7_v1"
    results = {}
    for stage in STAGES:
        index = read(verified_archive(project,"round31_r7_v1",f"{stage}/book_index.json",BASE))
        stages = {}
        for fee in COSTS:
            current = root/stage/"books"/fee/E0
            if not (current/"summary.json").is_file():
                continue
            prior = next(x for x in index if x["experiment"]==PRIOR_E0 and x["fee"]==fee)
            folder = old/stage/"books"/fee/PRIOR_E0
            for name,p in prior["books"].items():
                verify_hash(folder/name,p["sha256"])
                pd.testing.assert_frame_equal(pd.read_parquet(folder/name),pd.read_parquet(current/name),check_exact=True)
            stages[fee] = {"status":"EXACT","ledger_types":len(prior["books"]),
                           "terminal_nav":prior["terminal_nav"],"completed_trades":prior["completed_trades"]}
        assert S0 in stages
        results[stage] = stages
    write_json(root/"audit/e0_parity.json",results)


def ref_signal_identity(project,code):
    src = MAIN_REFS.get(code,"round31_r7_v1")
    parent = R30_COMMIT if src=="round30_r7_v1" else BASE
    path = project/"result"/src/"private/strategies"/code
    registered = read(verified_archive(project,src,"audit/execution_chains.json",parent))
    chain = registered["matrix"][code] if "matrix" in registered else registered[code]
    verify_hash(path/"daily_risk.parquet",chain["risk_state_sha256"])
    if chain.get("fused_sha256"):
        verify_hash(path/"pre_risk_fused.parquet",chain["fused_sha256"])
    if chain.get("signal_sha256"):
        verify_hash(path/"signals.parquet",chain["signal_sha256"])
    return {"chain":chain,"path":path,"parent":parent,"src":src}


def cached_references(project,root):
    links = []
    prior = read(root/"audit/inherited_data.json")
    for code in (*MAIN_REFS,NO_RISK):
        info = ref_signal_identity(project,code)
        src = info["src"]
        p = project/"result"/src
        chain = info["chain"]
        actor = read(verified_archive(project,src,"baseline_identity.json",info["parent"]))
        native_sha = actor.get("engine_sha256")
        if native_sha is None:
            native_sha = read(verified_archive(project,src,"audit/start.json",info["parent"]))["engine_sha256"]
        if actor["baseline_strategy_id"]!=BASELINE_STRATEGY_ID or native_sha!=read(root/"baseline_identity.json")["engine_sha256"]:
            raise AssertionError("Incompatible archive executor")
        source_data = read(verified_archive(project,src,"audit/inherited_data.json" if src=="round31_r7_v1" else
                      "audit/data_sources.json",info["parent"]))
        for item,h in prior["materialized"].items():
            if source_data["materialized"][item]!=h:
                raise AssertionError("Archive used a different execution snapshot")
        s = pd.read_parquet(info["path"]/"signals.parquet")
        for stage,(start,end) in STAGES.items():
            index = read(verified_archive(project,src,f"{stage}/book_index.json",info["parent"]))
            pred = s.loc[s.signal_date.between(start,end)].reset_index(drop=True)
            for fee in (COSTS if code!=NO_RISK else [S0]):
                record = next(x for x in index if x["experiment"]==code and x["fee"]==fee)
                source = p/stage/"books"/fee/code
                assert record["stage"]==stage and record["baseline_strategy_id"]==BASELINE_STRATEGY_ID
                assert record["data_version"]==chain["data_version"] and record["model_identity"]==chain["model_identity"]
                assert record["risk_state_sha256"]==chain["risk_state_sha256"]
                assert native.verify_identity(record,source)
                pd.testing.assert_frame_equal(native.plan_frame(pred).reset_index(drop=True),pd.read_parquet(source/"plans.parquet").reset_index(drop=True),check_exact=True)
                # Exact execution identity is bound to the original registration. Key includes
                # all loaded historical signals, archive engine+cost identity and risk inputs.
                hashvec = pd.util.hash_pandas_object(pred,index=False).to_numpy().tolist()
                ident = {k:record[k] for k in ("data_version","model_identity","risk_state_sha256","modifier") if k in record}
                if src=="round30_r7_v1":
                    ident = {k:record[k] for k in ("data_version","model_identity","five_head","ten_head","risk_input_identity","risk_state_sha256")}
                wrapper = sha256(archive_bytes(info["parent"],"core/round30_r7_v1/accounts.py")).hexdigest()
                original_reg = verified_archive(project,src,"audit/preregistration.json",info["parent"])
                domain = digest([prior["materialized"]["data/market.parquet"],native_sha,wrapper,sha256_file(original_reg)])
                expected = digest([domain,native.read_config(native.round7_fixed_sleeve_config()),COSTS[fee],True])
                if record["execution_identity"]!=expected:
                    raise AssertionError(f"Archive engine and fee identity mismatch: {code}/{stage}/{fee}")
                assert record["book_key"]==digest([stage,fee,code,record["execution_identity"],ident,hashvec])
                dest = root/stage/"books"/fee/code
                dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.is_symlink():
                    dest.symlink_to(source)
                assert dest.resolve()==source.resolve()
                links.append({"experiment":code,"source_round":src,"source_stage":stage,"source_fee":fee,"stage":stage,"fee":fee,
                              "source_commit":info["parent"],"source_relative":str(source.relative_to(project)),
                              "book_key":record["book_key"],"execution_identity":record["execution_identity"],
                              "source_book_index_sha256":sha256_file(p/stage/"book_index.json"),
                              "signal_sha256":sha256_file(info["path"]/"signals.parquet"),"ledgers_verified":len(record["books"])})
    pd.DataFrame(links).to_csv(root/"audit/cache_reuse.csv",index=False)
    return links


def finish(root,status):
    result,defined = [],[]
    for stage in STAGES:
        stage_results = []
        keys = [(x,f) for f in COSTS for x in MATRIX]+[(x,S0) for x in (HALF,BINARY,NO_RISK)]
        if stage==STAGE2:
            keys.append((RESTORE,S0))
        for code,fee in keys:
            path = root/stage/"books"/fee/code
            state = "VERIFIED_REFERENCE" if path.is_symlink() else "NATIVE_NEW" if path.is_dir() else status.get(FORMAL.get(code,(None,))[0],"MISSING")
            defined.append({"stage":stage,"fee":fee,"experiment":code,"status":state,
                            "role":"main" if code in MATRIX else "diagnostic"})
            if state in ("VERIFIED_REFERENCE","NATIVE_NEW"):
                item = read(path/"summary.json")
                if not native.verify_identity(item,path):
                    raise AssertionError("Native ledger signature changed")
                stage_results.append({**item,"round33_type":state})
        write_json(root/stage/"book_index.json",stage_results)
        result.extend(stage_results)
    ledger_index(root,result)
    df = pd.DataFrame(defined)
    df.to_csv(root/"audit/account_completion.csv",index=False)
    write_json(root/"audit/account_completion.json",{"main_slots":64,"diagnostic_slots":7,
               "by_role":df.groupby(["role","status"]).size().unstack(fill_value=0).to_dict(),
               "counts":df.status.value_counts().to_dict()})
