#!/usr/bin/env python3
"""Execute and publish the native fs00263 research."""

import argparse
import fcntl
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO)]


def main():
    # Load the versioned native hooks before shared historical helpers add Stock/src.
    from first_board_hermes import baseline, fixed_sleeve_backtest

    if any(not Path(m.__file__).resolve().is_relative_to(REPO/"src") for m in (baseline,fixed_sleeve_backtest)):
        raise RuntimeError("Round30 requires the versioned native source in the current worktree")
    from core.round30.contract import FLAGS

    p = argparse.ArgumentParser(description=__doc__,
                                epilog=" · ".join(f"{k}={str(v).lower() if isinstance(v,bool) else v}" for k,v in FLAGS.items()))
    p.add_argument("--project", type=Path, default=REPO.parents[1])
    p.add_argument("--through", choices=["legacy", "data", "factors", "train", "backtest", "analysis", "report"], default="report")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--publish", action="store_true")
    args = p.parse_args()
    project = args.project.resolve()
    if not REPO.is_relative_to(project) or not (project / "AGENTS.md").is_file():
        raise RuntimeError("Round30 worktree must be inside the research project")
    root = project / "result/round30"
    for name in ("audit", "data", "factors", "private", "logs"):
        (root / name).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(root / "private/matplotlib"))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(root / "private/numba"))
    with (root / "private/run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from core.round30.identity import audit
        identity = audit(root)
        if args.through == "legacy":
            from core.round30.legacy import reproduce
            reproduce(project, root, identity, args.workers, args.resume)
        else:
            from core.round30.pipeline import run
            run(args, project, root, identity)


if __name__ == "__main__":
    main()
