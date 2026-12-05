#!/usr/bin/env python3
"""Execute the frozen Round31 native-R7 research."""
import argparse
import fcntl
import os
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/"src"),str(REPO)]


def main():
    from first_board_hermes import baseline,fixed_sleeve_backtest
    if not all(Path(m.__file__).resolve().is_relative_to(REPO/"src") for m in (baseline,fixed_sleeve_backtest)):
        raise RuntimeError("Load the pinned native source")
    from core.round31_r7_v1.contract import BRANCH, E0, FEATURES, MATRIX, NO_RISK, S0, COSTS, VARIANTS
    from core.round31_r7_v1.inputs import prepare
    from core.round30_r7_v1.baseline import read
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through",choices=("prepare","baseline","fip","factors","backtest","report"),default="report")
    parser.add_argument("--workers",type=int,default=14)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--publish",action="store_true")
    args=parser.parse_args()
    project=REPO.parents[1]
    if not (project/"AGENTS.md").is_file():
        raise RuntimeError("Run the isolated worktree inside the research project")
    root=project/"result"/BRANCH
    for area in ("data","private","audit","cache","diagnostics","factors","logs"):
        (root/area).mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR",str(root/"private/matplotlib"))
    os.environ.setdefault("NUMBA_CACHE_DIR",str(root/"private/numba"))
    with (root/"private/run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=prepare(project,root)
        if args.through=="prepare":
            return
        from core.round31_r7_v1 import accounts
        if not (args.resume and (root/"audit/baseline_replay.json").exists()):
            accounts.run(project,root,[E0,NO_RISK],[S0],args.workers,args.resume)
            accounts.parity(project,root)
        if args.through=="baseline":
            return
        from core.round31_r7_v1.factor_data import materialize
        from core.round31_r7_v1.train import train
        trial=("P2","RET60") if args.through=="fip" else tuple(FEATURES)
        status=materialize(project,root,trial,args.workers,args.resume)
        if args.through=="factors":
            return
        live=[factor for factor in trial if status[factor]=="COMPLETE"]
        for factor in live:
            train(root,factor,args.workers,args.resume)
        if args.through=="fip":
            codes=[x for x,(f,m) in VARIANTS.items() if f in live]
            accounts.run(project,root,codes,[S0],args.workers,args.resume)
            return
        full=[E0,*[x for x,(f,m) in VARIANTS.items() if f in live],NO_RISK]
        if not (args.resume and (root/"audit/account_completion.json").exists()):
            # Run every main S0 before the fee stresses.
            accounts.run(project,root,full,[S0],args.workers,args.resume)
            accounts.run(project,root,full,list(COSTS)[1:],args.workers,args.resume)
        accounts.finalize(root,{x:status[f] for x,(f,m) in VARIANTS.items()})
        if args.through=="backtest":
            return
        from core.round31_r7_v1.analysis import analyze
        verdict=analyze(project,root,status,args.resume)
        from core.round31_r7_v1.diagnostics import evidence
        evidence(project,root,status)
        from core.round31_r7_v1.report import render
        render(project,root,identity,verdict)
        if args.publish:
            from core.round31_r7_v1.publish import push
            push(root)


if __name__=="__main__":
    main()
