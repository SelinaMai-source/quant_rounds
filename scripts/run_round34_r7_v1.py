#!/usr/bin/env python3
"""Run the fixed R7 CogAlpha research with stage-level restart."""
import argparse
import fcntl
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
PROJECT = REPO.parents[1]
ROOT = PROJECT / "result/round34_r7_v1"
REVISION = ROOT / "revision_20261211"
sys.path[:0] = [str(REPO / "src"), str(REPO)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "baseline", "core", "input-audit", "ablation", "pilot",
                                            "mine", "evaluate", "report", "all"),
                        default="all")
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=4)
    parser.add_argument("--run-id", default="round34-r7-v2")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    (ROOT / "private").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "private/matplotlib"))
    with (ROOT / "private/run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from core.round34_r7_v1 import baseline

        if args.stage == "prepare":
            baseline.prepare(REPO, PROJECT, ROOT)
        elif args.stage == "baseline":
            baseline.replay(REPO, PROJECT, ROOT, args.workers, args.resume)
        else:
            from core.round34_r7_v1 import workflow

            workflow.run(REPO, PROJECT, ROOT, REVISION, args)


if __name__ == "__main__":
    main()
