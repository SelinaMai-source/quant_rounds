#!/usr/bin/env python3
"""Run the bounded Round28.1 diagnostics and native sizing replays."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=REPO.parents[1])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--through", choices=("data", "features", "train", "backtest", "analysis", "report"), default="report")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()
    if not REPO.is_relative_to(project) or not (project / "AGENTS.md").exists():
        raise ValueError("Run from a worktree inside the research project")
    root = project / "result/round28_1"
    for name in ("audit", "data", "diagnostics", "private", "logs"):
        (root / name).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(root / "private/matplotlib"))
    with (root / "private/run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, project, root)


def run(args, project, root):
    from core.round27.io import write_json
    from core.round28.contract import COSTS, STAGES, digest
    from core.round28_1.contract import BASE, BRIDGE_DATES, COUNTERFACTUAL, FLAGS, SLOT
    from core.round28_1.shared import verify_round28

    old = verify_round28(project, root / "audit")
    config = {"base": BASE, "bridge": BRIDGE_DATES, "stages": STAGES, "costs": COSTS, "budget_slot": SLOT,
              "new_replays": COUNTERFACTUAL, "replacement_models": 0, "diagnostic_bands": ["2018–2023", "2024–2025", "2026"],
              "f3_condition": ["g1_ret_5", "h8_pullback_from_20d_high"], "quantiles": "average rank, no splitting ties",
              "round28_reuse_sha256": digest(json.loads((root / "audit/round28_reuse.json").read_text())), **FLAGS}
    config["sha256"] = digest(config)
    path = root / "audit/preregistration.json"
    if path.is_file() and json.loads(path.read_text()) != json.loads(json.dumps(config)):
        raise ValueError("existing Round28.1 contract differs")
    write_json(path, config)
    if args.through in ("data", "train"):
        return
    if args.through in ("backtest", "analysis", "report"):
        from core.round28_1.budget import execute
        if not args.resume or not (root / "audit/budget_execution.json").exists():
            execute(project, root, old, args.workers, args.resume)
    if args.through == "backtest":
        return
    from core.round28_1.diagnostics import diagnostics
    diagnostics(project, root, old, args.resume)
    if args.through in ("features", "analysis"):
        return
    from core.round28_1.report import report
    report(project, root, old)
    if args.publish:
        from core.round28_1.publish import publish
        publish(root, "round28.1", BASE)


if __name__ == "__main__":
    main()
