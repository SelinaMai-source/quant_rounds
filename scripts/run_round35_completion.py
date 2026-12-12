#!/usr/bin/env python3
"""Develop and confirm V2 batches from durable, partitioned checkpoints."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import os
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[1]
PROJECT=REPO.parents[1]
LEGACY=PROJECT/"result/round35_r7_v1"
CREDENTIALS=PROJECT/"CoAlpha"
FRAMEWORK=CREDENTIALS/".local/public-factor-v2"
sys.path[:0]=[str(REPO/"src"),str(REPO),str(FRAMEWORK/"src")]


def run_stage(args,root,stage,batch):
    from coalpha.state import Blocked, lock, read, write
    from core.round35_r7_v1.completion import preparation
    if stage=="prepare":
        preparation.initialize(REPO,LEGACY,root,FRAMEWORK)
        preparation.materialize(LEGACY,root,development=True)
        from core.round35_r7_v1.completion import audit
        audit.completion_matrix(root)
        return
    if stage=="discover":
        from coalpha.routing_campaign import Campaign
        dest=root/"private/discovery"
        with lock(dest/"run.lock"):
            run=Campaign(CREDENTIALS,dest,root/"private/development",root.name,
                         role="round35_state",role_cap=("COALPHA_R35_BUDGET_CNY",20),reference_amount=120000)
            data=run.batch(batch)
        write(root/"audit/discovery_progress.json",{"status":"BATCH_DISCOVERED","batch":batch,
                    "counts":dict(Counter(x["status"] for x in data))})
        return
    from core.round35_r7_v1.completion import alternatives, audit, ledger_runs, research
    if stage=="legacy":
        from coalpha.routing_campaign import evidence
        import pandas as pd
        ledger_runs.legacy_pilot(LEGACY,root,args.workers)
        f=pd.read_parquet(LEGACY/"private/generation"/f"{ledger_runs.LEGACY_FACTOR}-development.parquet")
        p=pd.read_parquet(root/"private/development/target.parquet")
        pd.DataFrame(evidence(f,p)).to_csv(root/"legacy_g1_discrimination.csv",index=False)
        return
    if stage=="develop":
        with lock(root/"private/development_books.lock"):
            research.development(LEGACY,root,batch,args.workers,partial=args.partial)
        return
    if stage=="confirm":
        with lock(root/"private/confirmation_books.lock"):
            research.confirmation(LEGACY,root,CREDENTIALS,batch,args.workers)
        return
    if stage=="ten":
        alternatives.ten_decision(LEGACY,root)
        return
    if stage=="alternatives":
        alternatives.run(REPO,LEGACY,root,CREDENTIALS,batch,args.workers)
        return
    if stage=="reference":
        from core.round35_r7_v1.completion import native_audit
        audit.provider_scope(LEGACY,root)
        audit.old_registry(REPO,LEGACY,root)
        audit.run(LEGACY,root,development=True)
        audit.run(LEGACY,root,development=False)
        native_audit.risk(LEGACY,root,args.workers)
        native_audit.ablations_by_period(LEGACY,root)
        return
    if stage=="figures":
        os.environ.setdefault("MPLCONFIGDIR",str(root/"private/mpl"))
        from core.round35_r7_v1.completion.figures import run
        run(LEGACY,root)
        return
    if stage=="export":
        from core.round35_r7_v1.completion import delivery
        state=read(root/"campaign_progress.json")["status"]
        if state not in ("BLOCKED_API","BLOCKED_DATA","BLOCKED_ENV","PAUSED_BUDGET",
                         "WAITING_NEW_CONFIRMATION_DATA","TARGET_REACHED_PENDING_DELIVERY"):
            raise ValueError("Export requires a terminal research checkpoint")
        delivery.framework_snapshot(root,FRAMEWORK)
        delivery.quant_snapshot(root)
        return
    if stage=="benchmark":
        import resource
        import pandas as pd
        from core.round35_r7_v1.contract import E0, S0, STAGES
        from core.round35_r7_v1.router import Replay
        panel=root/"private/development"
        replay=Replay(root,pd.read_parquet(panel/"state.parquet"),
                      pd.read_parquet(panel/"target.parquet"),1,True)
        scope=next(iter(STAGES.values()))
        stage="v2_benchmark"
        book=ledger_runs.receipt(root,stage,"BENCHMARK_E0_FIXED",S0)
        if not (root/"native_benchmark.json").exists():
            started=time.monotonic()
            replay.books({stage:scope},{"BENCHMARK_E0_FIXED":replay.static(E0,"fixed")},(S0,))
            elapsed=time.monotonic()-started
            native=read(book/"summary.json")
            write(root/"native_benchmark.json",{
                "accounts":1,"sizing":"one full 2018–2025 static E0, S0 native book",
                "wall_seconds":elapsed,"child_peak_rss_kib":resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                "parent_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "terminal_nav":native["terminal_nav"],"hashes":native["books"],
                "serial_4000_accounts_hours_at_anchor_rate":elapsed*4000/3600})
        return
    if stage=="controls":
        import pandas as pd
        from core.round35_r7_v1.router import Replay
        panel=preparation.materialize(LEGACY,root,development=False)
        state=pd.read_parquet(panel/"state.parquet")
        labels=pd.read_parquet(panel/"target.parquet")
        work=Replay(root,state,labels,args.workers,True)
        with lock(root/"private/confirmation_books.lock"):
            ledger_runs.build_controls(work,LEGACY)
            rows=[]
            from core.round35_r7_v1.contract import STAGES
            from core.round30_r7_v1.contract import COSTS
            for phase,bounds in STAGES.items():
                for fee in COSTS:
                    for folder in sorted((root/phase/"books"/fee).iterdir()):
                        if folder.name.startswith(("STATIC","G2__control_")):
                            rows.append(ledger_runs.account_metrics(root,phase,folder.name,fee,bounds))
            pd.DataFrame(rows).to_csv(root/"private/isolated_reports/g2_controls.csv",index=False)
            from core.round35_r7_v1.completion.native_audit import controls_by_period
            controls_by_period(root)
        return
    raise ValueError(f"Unsupported stage {stage}")


def main():
    from coalpha.state import Blocked, lock, read, write
    from core.round35_r7_v1.completion.progress import summarize

    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--campaign",default="r35_v2_20261212")
    parser.add_argument("--stage",default="run",choices=("run","prepare","legacy","discover","develop","confirm",
                        "reference","controls","alternatives","ten","figures","benchmark","report","export"))
    parser.add_argument("--batch",type=int,default=1)
    parser.add_argument("--partial",action="store_true",help="Audit an unfinished batch without freezing candidates")
    parser.add_argument("--workers",type=int,default=16)
    args=parser.parse_args()
    if not args.campaign.replace("_","").replace("-","").isalnum() or not 1<=args.workers<=32:
        parser.error("Invalid campaign or CPU worker count")
    root=LEGACY/"completion_v2"/args.campaign
    if args.stage=="report":
        old=read(root/"campaign_progress.json") if (root/"campaign_progress.json").is_file() else {"status":"RUNNING"}
        summarize(root,CREDENTIALS,old["status"],old.get("reason",""))
        return
    if args.stage!="run":
        try:
            run_stage(args,root,args.stage,args.batch)
        except Blocked as exc:
            phase="PAUSED_BUDGET" if "BUDGET" in exc.status else "BLOCKED_API"
            write(root/f"audit/{args.stage}_blocker.json",{"status":phase,"provider_status":exc.status,"reason":exc.reason})
            print(f"{phase}: {exc.status} {exc.reason}",flush=True)
            sys.exit(4)
        return

    with lock(root/"private/coordinator.lock"):
        run_stage(args,root,"prepare",args.batch)
        batch=args.batch
        retry=0
        last=len(list((root/"private/discovery/api").glob("*.json")))
        env=dict(os.environ)
        env.update(PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
        env.setdefault("DEEPSEEK_CONCURRENCY","1")
        while True:
            progress=summarize(root,CREDENTIALS,"RUNNING")
            if progress["research_qualified"]>=50:
                summarize(root,CREDENTIALS,"TARGET_REACHED_PENDING_DELIVERY")
                return
            print("coordinator batch",batch,"accepted",progress["research_qualified"],flush=True)
            for stage in ("discover","develop","confirm"):
                log=root/"private/logs"/f"{batch:05d}-{stage}.log"
                log.parent.mkdir(parents=True,exist_ok=True)
                started=time.time()
                with log.open("a") as f:
                    job=subprocess.run([sys.executable,__file__,"--campaign",args.campaign,"--stage",stage,
                                        "--batch",str(batch),"--workers",str(args.workers)],
                                        env=env,stdout=f,stderr=subprocess.STDOUT)
                if job.returncode!=0:
                    blocker=root/f"audit/{stage}_blocker.json"
                    detail=read(blocker) if blocker.is_file() and blocker.stat().st_mtime>=started else {}
                    if detail.get("provider_status")=="API_RATE_LIMITED":
                        n=len(list((root/"private/discovery/api").glob("*.json")))
                        retry=0 if n>last else retry+1
                        last=n
                        if retry<=2:
                            print("Gateway cooldown before resuming same unfinished batch",batch,flush=True)
                            time.sleep(65)
                            break
                    status=detail.get("status","BLOCKED_ENV")
                    reason=detail.get("reason",f"{stage} subprocess exited with code {job.returncode}, see {log.name}")
                    summarize(root,CREDENTIALS,status,reason)
                    print(status,reason,flush=True)
                    return
            else:
                summary=summarize(root,CREDENTIALS,"RUNNING")
                print("finished",batch,"research-qualified",summary["research_qualified"],
                      "proposals",summary["actual_proposals"],flush=True)
                batch+=1
                retry=0
                continue


if __name__=="__main__":
    main()
