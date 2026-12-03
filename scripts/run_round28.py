#!/usr/bin/env python3
"""Run and verify Round 28 from the server's archived Round 27 research inputs."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO)]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=REPO.parents[1],
                        help="Research project containing the Round 27 source archives")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--through", choices=("data", "train", "accounts", "report"), default="report")
    parser.add_argument("--publish", action="store_true", help="Commit the allowlisted Round 28 files and push the current Round 28 branch")
    return parser.parse_args()


def checked_tests(root):
    from core.round27.io import write_json

    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO)]),
           "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    launch = "import first_board_hermes, pytest, sys; sys.exit(pytest.main(sys.argv[1:]))"
    command = [sys.executable, "-c", launch, "-q", "-p", "no:cacheprovider",
               "--basetemp", str(root / "private" / "pytest"), "tests/test_round28.py"]
    process = subprocess.run(command, cwd=REPO, env=env, text=True, capture_output=True)
    (root / "logs" / "pytest.log").write_text(process.stdout + process.stderr)
    process.check_returncode()
    write_json(root / "audit" / "tests.json", {"status": "PASS", "output": process.stdout.strip(),
                                               "module": "tests/test_round28.py"})


def run(args, project, root):
    from core.round27.io import write_json
    from core.round28.audit import definition
    from core.round28.contract import digest, preregistration
    from core.round28.data import data_inventory, materialize
    from core.stock_readonly import sha256_file

    audit = root / "audit"
    inventory = audit / "data_manifest.json"
    minute = audit / "minute_definition.json"
    registration = audit / "preregistration.json"
    factor = root / "factors/factor_panel.parquet"
    complete = audit / "factor_recompute.json"
    if not args.resume or not inventory.exists():
        data_inventory(project, audit)
    if not args.resume or not minute.exists():
        definition(project, audit)
    config = json.loads((REPO / "configs/round28/economic_gate.json").read_text())
    frozen = {**preregistration(config), "input_data_version": json.loads(inventory.read_text())["version"],
              "definition_audit_status": json.loads(minute.read_text())["status"]}
    frozen["preregistration_sha256"] = digest(frozen)
    if registration.exists() and args.resume:
        existing = json.loads(registration.read_text())
        if existing["preregistration_sha256"] != frozen["preregistration_sha256"]:
            raise RuntimeError("Existing Round 28 preregistration differs from this source/configuration")
    else:
        write_json(registration, frozen)
    regenerate = not (args.resume and factor.exists() and complete.exists()
                      and sha256_file(factor) == json.loads(complete.read_text())["factor_panel_sha256"])
    if regenerate:
        materialize(project, root)
    if args.through == "data":
        return
    from core.round28.train import train_all
    from core.round28.analysis import factor_evidence

    fit_summary = audit / "model_hashes.csv"
    if not args.resume or regenerate or not fit_summary.exists():
        train_all(project, root, args.workers, args.resume)
    if args.through == "train":
        return
    from core.round28.backtest import execute
    from core.round28.contract import STAGES
    from core.round28.verify import verify

    if not args.resume or regenerate or not all((root / stage / "book_index.json").exists() for stage in STAGES):
        execute(project, root, args.workers, args.resume)
    if args.through == "accounts":
        return
    from core.round28.analysis import analyze_stage, phase_label_audit
    from core.round28.report import report

    if not args.resume or regenerate or not (root / "factors" / "factor_evidence.csv").exists():
        factor_evidence(project, root)
    for stage in STAGES:
        if not args.resume or regenerate or not (root / stage / "summary.csv").exists():
            analyze_stage(project, root, stage)
    phase_label_audit(project, root)
    checked_tests(root)
    verify(root)
    report(project, root)
    if args.publish:
        from core.round28.publish import publish
        publish(root)


def main():
    args = arguments()
    project = args.project.expanduser().resolve()
    if not (project / "AGENTS.md").exists() or not REPO.is_relative_to(project):
        raise ValueError("Choose the research project containing this worktree and its Round 27 archives")
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    if args.publish and args.through != "report":
        raise ValueError("--publish requires the verified report")
    root = project / "result" / "round28"
    for name in ("audit", "logs", "private", "data", "factors"):
        (root / name).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(root / "private" / "matplotlib"))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(root / "private" / "numba"))
    from core.round27.io import write_json

    with (root / "private" / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = datetime.now(timezone.utc)
        try:
            run(args, project, root)
        finally:
            write_json(root / "logs" / "latest_invocation.json", {
                "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
                "through": args.through, "resume": args.resume, "workers": args.workers,
            })


if __name__ == "__main__":
    main()
