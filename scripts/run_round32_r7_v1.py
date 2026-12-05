#!/usr/bin/env python3
"""Reproduce Round32 in its isolated project worktree."""
import argparse
import fcntl
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO/"src"),str(REPO)]


def main():
    from first_board_hermes import baseline,fixed_sleeve_backtest
    if not all(Path(m.__file__).resolve().is_relative_to(REPO/"src") for m in (baseline,fixed_sleeve_backtest)):
        raise RuntimeError("Use the pinned native executor")
    from core.round32_r7_v1.contract import BRANCH,COSTS,E0,MATRIX,S0
    from core.round32_r7_v1 import inputs,accounts
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["prepare","baseline","data","fit","backtest","all"],default="all")
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--factor",choices=["P1","P3","NOISE"])
    p.add_argument("--resume",action="store_true")
    args = p.parse_args()
    project = REPO.parents[1]
    root = project/"result"/BRANCH
    for name in ("audit","cache","logs","data","factors","diagnostics","private/scopes"):
        (root/name).mkdir(parents=True,exist_ok=True)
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
        from core.round32_r7_v1.data import materialize,prepare_noise
        if args.stage=="fit":
            if not args.factor:
                p.error("--stage fit requires --factor")
            from core.round32_r7_v1.train import train
            if args.factor=="NOISE" and not (root/"audit/factor_NOISE.json").is_file():
                prepare_noise(root)
            for code,(factor,mode) in MATRIX.items():
                if factor==args.factor:
                    train(root,code,factor,mode,args.workers,args.resume)
            return
        status = materialize(project,root,args.resume)
        if args.stage=="data":
            return
        from core.round32_r7_v1.train import train
        codes = [E0]
        for code,(factor,mode) in MATRIX.items():
            if factor!="E0" and status[factor]=="COMPLETE":
                train(root,code,factor,mode,args.workers,args.resume)
                codes.append(code)
        accounts.run(project,root,codes,list(COSTS),args.workers,args.resume)
        accounts.parity(project,root)
        accounts.finalize(root,status)
        from core.round32_r7_v1.verify import accounts as verify_accounts
        verify_accounts(root)
        if args.stage=="backtest":
            return
        from core.round32_r7_v1.report import report
        report(project,root,status)


if __name__ == "__main__":
    main()
