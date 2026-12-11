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
                                            "mine", "evaluate", "report", "factor-v1", "factor-v1-dual-head", "all"),
                        default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--run-id", default="round34-r7-v2")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    max_workers = 32 if args.stage == "factor-v1-dual-head" else 16
    if not 1 <= args.workers <= max_workers:
        parser.error(f"--workers must be between 1 and {max_workers} for this stage")
    (ROOT / "private").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "private/matplotlib"))
    with (ROOT / "private/run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from core.round34_r7_v1 import baseline

        if args.stage == "prepare":
            baseline.prepare(REPO, PROJECT, ROOT)
        elif args.stage == "baseline":
            baseline.replay(REPO, PROJECT, ROOT, args.workers, args.resume)
        elif args.stage == "factor-v1":
            from core.round34_r7_v1.workflow import framework, revision_inputs

            path, ref = framework(PROJECT)
            from coalpha.state import lock
            from core.round34_r7_v1 import factor_v1_study

            study = ROOT / "factor_v1_sweep"
            with lock(study / "run.lock"):
                revision_inputs(ROOT, study)
                factor_v1_study.run(REPO, ROOT, study, path, ref, study / "report", args.workers, args.resume)
        elif args.stage == "factor-v1-dual-head":
            from core.round34_r7_v1.workflow import framework, revision_inputs

            path, ref = framework(PROJECT)
            from coalpha.state import lock
            from core.round34_r7_v1 import dual_head_study

            study = ROOT / "factor_v1_dual_head"
            with lock(study / "run.lock"):
                revision_inputs(ROOT, study)
                dual_head_study.run(REPO, study, path, ref, args.workers, args.resume)
        else:
            from core.round34_r7_v1 import workflow

            workflow.run(REPO, PROJECT, ROOT, REVISION, args)


if __name__ == "__main__":
    main()
