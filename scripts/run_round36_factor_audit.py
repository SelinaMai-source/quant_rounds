#!/usr/bin/env python3
"""Run staged Round36 factor importance research against the original native baseline."""
from argparse import ArgumentParser
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[1]
PROJECT=REPO.parents[1]
sys.path[:0]=[str(REPO),str(REPO/"src"),str(PROJECT/"CoAlpha/.local/public-factor-v2/src")]
ROOT=PROJECT/"result/round36_baseline_v1_factor_audit"
OLD=ROOT.parent/"round35_r7_v1"


def main():
    from coalpha.state import lock
    from core.round36_baseline_v1 import native

    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("legacy","core","native","prediction","report","all"),default="all")
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    if not 1<=args.workers<=24:
        parser.error("workers must be between 1 and 24")
    with lock(ROOT/"private"/f"{args.stage}.lock"):
        if args.stage=="legacy":
            native.initial(REPO,ROOT,OLD)
        if args.stage in ("core","native","all"):
            native.run(REPO,ROOT,OLD,args.workers,core_only=args.stage=="core")
        if args.stage in ("all","prediction"):
            from core.round36_baseline_v1.prediction import run
            run(REPO,ROOT,OLD,args.workers)
        if args.stage in ("all","report"):
            from core.round36_baseline_v1.reporting import run
            run(REPO,ROOT,OLD)


if __name__=="__main__":
    main()
