#!/usr/bin/env python3
"""Execute frozen Round33 research and its native ledger diagnostics."""
import argparse
import fcntl
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO/"src"),str(REPO)]


def main():
    from first_board_hermes import baseline,fixed_sleeve_backtest
    assert all(Path(m.__file__).resolve().is_relative_to(REPO/"src") for m in (baseline,fixed_sleeve_backtest))
    from core.round33_r7_v1.contract import BINARY,BRANCH,COSTS,E0,FEATURES,FORMAL,HALF,RESTORE,S0
    from core.round33_r7_v1 import accounts,inputs
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("prepare","baseline","data","diagnostics","backtest","all"),default="all")
    parser.add_argument("--workers",type=int,default=14)
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    project = REPO.parents[1]
    root = project/"result"/BRANCH
    for area in ("audit","cache","data","factors","diagnostics","logs","private/scopes"):
        (root/area).mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR",str(root/"private/matplotlib"))
    with (root/"private/run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        inputs.prepare(project,root)
        if args.stage=="prepare":
            return
        if not (args.resume and (root/"audit/e0_parity.json").is_file()):
            accounts.run(project,root,[E0],[S0],args.workers,args.resume)
            accounts.parity(project,root)
        if args.stage=="baseline":
            return
        if args.stage=="diagnostics":
            accounts.run(project,root,[HALF,BINARY,RESTORE],[S0],args.workers,args.resume)
            return
        from core.round33_r7_v1.data import materialize
        from core.round33_r7_v1.train import train
        status = materialize(project,root,args.resume)
        if args.stage=="data":
            return
        for f in FEATURES:
            if status[f]=="COMPLETE":
                train(root,f,args.workers,args.resume)
        live = [E0,*[x for x,(f,m) in FORMAL.items() if status[f]=="COMPLETE"]]
        accounts.run(project,root,[*live,HALF,BINARY,RESTORE],list(COSTS),args.workers,args.resume)
        accounts.parity(project,root)
        accounts.cached_references(project,root)
        accounts.finish(root,status)
        if args.stage=="backtest":
            return
        from core.round33_r7_v1.report import report
        report(project,root,status)


if __name__=="__main__":
    main()
