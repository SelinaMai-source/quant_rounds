#!/usr/bin/env python3
"""Verify and execute corrected Round30 with R7_FS01122_DUAL90_10_CLEAN."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/"src"),str(REPO)]


def main():
    from first_board_hermes import baseline as engine_ranker, fixed_sleeve_backtest
    if any(not Path(p.__file__).resolve().is_relative_to(REPO/"src") for p in (engine_ranker,fixed_sleeve_backtest)):
        raise RuntimeError("Expected the versioned native R7 ranker and execution engine")
    from core.round27.io import write_json
    from core.round30_r7_v1.baseline import gates_ab, legacy_27, read
    from core.round30_r7_v1.contract import BASE, BRANCH
    from core.round30_r7_v1.inputs import freeze,prepare
    from core.stock_readonly import sha256_file
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=REPO.parents[1])
    p.add_argument("--through",choices=("gates","data","train","backtest","analysis","report"),default="report")
    p.add_argument("--workers",type=int,default=16)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--publish",action="store_true")
    a=p.parse_args()
    project=a.project.resolve()
    if not REPO.is_relative_to(project) or not (project/"AGENTS.md").is_file():
        raise RuntimeError("Expected an isolated research worktree inside the authorized project")
    root=project/"result"/BRANCH
    for name in ("audit","data","private","logs","factors","diagnostics"):
        (root/name).mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR",str(root/"private/matplotlib"))
    os.environ.setdefault("NUMBA_CACHE_DIR",str(root/"private/numba"))
    with (root/"private/run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=root/"audit/start.json"
        if not start.exists():
            git=lambda *cmd:subprocess.check_output(["git","-C",str(REPO),*cmd],text=True).strip()
            write_json(start,{"design_commit":BASE,"starting_commit":git("rev-parse","HEAD"),"branch":git("branch","--show-current"),
                              "tracked_remote":git("rev-parse","origin/round30"),"project":str(project),
                              "ranker_sha256":sha256_file(Path(engine_ranker.__file__)),"engine_sha256":sha256_file(Path(fixed_sleeve_backtest.__file__))})
        identity=gates_ab(project,root,resume=a.resume)
        if not (a.resume and (root/"audit/round27_snapshot_reproduction.json").exists()):
            legacy_27(project,root,project/"result/round27/prepared")
        if a.through=="gates":
            return
        registered=freeze(root,prepare(project,root,identity),identity)
        if a.through=="data":
            return
        fit=root/"audit/training.json"
        model_cache=read(fit) if a.resume and fit.exists() else {}
        if not (model_cache.get("registration_sha256")==registered["sha256"] and all(
             (root/"private/scopes"/name).exists() and sha256_file(root/"private/scopes"/name)==h
             for name,h in model_cache.get("scopes",{}).items())):
            from core.round30_r7_v1.models import train
            train(project,root,a.workers,a.resume)
        if a.through=="train":
            return
        from core.round30_r7_v1.accounts import execute
        execute(project,root,a.workers,a.resume)
        if a.through=="backtest":
            return
        from core.round30_r7_v1.analysis import analyze
        winners=analyze(project,root,a.resume)
        from core.round30_r7_v1.diagnostics import evidence
        evidence(root,a.workers,a.resume)
        if a.through=="analysis":
            return
        from core.round30_r7_v1.report import render
        render(root,identity,winners)
        if a.publish:
            from core.round30_r7_v1.publish import push
            push(root)


if __name__=="__main__":
    main()
