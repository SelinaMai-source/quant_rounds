"""Native accounts and Round31 parity, including independent native ledger hashes."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

import pandas as pd

from core.round27.io import write_json,write_parquet
from core.round28_1.shared import ledger_index
from core.round30_r7_v1 import accounts as runner
from core.round30_r7_v1.baseline import SIG,fuse,read,scale,verify_hash
from core.round7.risk import auction_and_style
from core.stock_readonly import sha256_file

from .contract import COSTS,E0,MATRIX,PRIOR_E0,S0,STAGES,digest


def prepare_signals(project,root,codes):
    inherited = read(root/"audit/inherited_data.json")
    old = project/"result/round31_r7_v1"
    old_chain = read(old/"audit/execution_chains.json")[PRIOR_E0]
    five,base_ten = (pd.read_parquet(root/f"private/scopes/{h}_base.parquet") for h in ("five","ten"))
    risk = pd.read_parquet(root/"data/risk_panel.parquet")
    context = pd.read_parquet(root/"data/context.parquet")
    gaps = risk[SIG+["d1_open_gap"]]
    shared = auction_and_style(risk)
    meta = {}
    for code in codes:
        factor,method = MATRIX[code]
        model = inherited["baseline_scopes"]["ten_base.parquet"]
        fhash = None
        ten = base_ten
        if code != E0:
            trained = read(root/"audit"/f"fit_{code}.json")
            scope = root/"private/scopes"/f"ten_{code}.parquet"
            verify_hash(scope,trained["scope_sha256"])
            ten = pd.read_parquet(scope)
            model = trained["model_identity"]
            fhash = trained["factor_sha256"]
        alpha = fuse(five,ten,gaps)
        signals,states,rules = scale(alpha,context,shared)
        dest = root/"private/strategies"/code
        hashes = {}
        for name,frame in (("pre_risk_fused",alpha),("daily_risk",states),("signals",signals)):
            path = dest/f"{name}.parquet"
            if code == E0:
                ref = old/"private/strategies"/PRIOR_E0/path.name
                if name == "daily_risk":
                    verify_hash(ref,old_chain["risk_state_sha256"])
                pd.testing.assert_frame_equal(frame,pd.read_parquet(ref),check_exact=True)
            write_parquet(path,frame)
            hashes[name] = sha256_file(path)
        identity = {"data_version":digest([inherited["data_version"],fhash]),
                    "model_identity":digest([inherited["baseline_scopes"]["five_base.parquet"],model]),
                    "risk_state_sha256":hashes["daily_risk"]}
        runner.SIGNALS[code] = signals
        runner.IDENTITIES[code] = identity
        meta[code] = {**identity,"factor":factor,"method":method,"hashes":hashes,"rules":rules}
    write_json(root/"audit/execution_chains.json",meta)


def run(project,root,codes,fees,workers,resume):
    runner.ROOT,runner.RESUME = root,resume
    prepare_signals(project,root,codes)
    if runner.MARKET is None:
        runner.setup_market(root,read(root/"audit/inherited_data.json"))
    jobs = [(stage,fee,code) for stage in STAGES for fee in fees for code in codes]
    with ProcessPoolExecutor(min(workers,len(jobs)),mp_context=get_context("fork")) as pool:
        result = list(pool.map(partial(runner._book,baseline=E0),jobs))
    print(f"Accounts {len(result)}, resumed {sum(reused for _,reused in result)}",flush=True)


def parity(project,root):
    prior = project/"result/round31_r7_v1"
    rows = {}
    for stage in STAGES:
        prior_index = read(prior/stage/"book_index.json")
        fees = {}
        for fee in COSTS:
            old = prior/stage/"books"/fee/PRIOR_E0
            new = root/stage/"books"/fee/E0
            if fee!=S0 and not (new/"summary.json").is_file():
                continue
            ref = next(x for x in prior_index if x["experiment"]==PRIOR_E0 and x["fee"]==fee)
            for name,item in ref["books"].items():
                verify_hash(old/name,item["sha256"])
                pd.testing.assert_frame_equal(pd.read_parquet(old/name),pd.read_parquet(new/name),check_exact=True)
            fees[fee] = {"status":"EXACT","terminal_nav":ref["terminal_nav"],"ledgers":len(ref["books"])}
        rows[stage] = fees
    write_json(root/"audit/e0_parity.json",rows)


def finalize(root,status):
    records,books = [],[]
    for stage in STAGES:
        stage_books = []
        for code,(factor,_) in MATRIX.items():
            for fee in COSTS:
                path = root/stage/"books"/fee/code/"summary.json"
                if path.is_file():
                    item = read(path)
                    assert runner.verify_identity(item,path.parent)
                    stage_books.append(item)
                records.append({"stage":stage,"fee":fee,"experiment_id":code,
                    "status":"COMPLETE" if path.is_file() else status[factor]})
        write_json(root/stage/"book_index.json",stage_books)
        books.extend(stage_books)
    ledger_index(root,books)
    pd.DataFrame(records).to_csv(root/"audit/account_completion.csv",index=False)
    write_json(root/"audit/account_completion.json",{"planned":len(records),"completed":len(books),
               "execution":"original native engine","eq_references":0})
