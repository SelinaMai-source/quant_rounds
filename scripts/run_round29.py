#!/usr/bin/env python3
"""Execute the preregistered Round29 stages and resume verified artifacts."""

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
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    p = args.project.resolve()
    if not REPO.is_relative_to(p) or not (p / "AGENTS.md").exists():
        raise ValueError("Run from a worktree inside the research project")
    root = p / "result/round29"
    for name in ("audit", "factors", "data", "diagnostics", "logs", "private"):
        (root / name).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(root / "private/matplotlib"))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(root / "private/numba"))
    with (root / "private/run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, p, root)


def run(args, project, root):
    from core.round27.io import write_json
    from core.round28.contract import digest
    from core.stock_readonly import sha256_file
    from core.round29 import data, factors
    from core.round29.contract import CONFIG

    audit = root / "audit"
    inv = audit / "data_manifest.json"
    if not args.resume or not inv.exists():
        data.inventory(project, root)
    if args.through == "data":
        return
    prior = project / "result/round28/audit/verification.json"
    frozen = {**CONFIG, "data_version": json.loads(inv.read_text())["input_version"],
              "canonical_economic_threshold_sha256": json.loads(prior.read_text())["canonical_economic_threshold_sha256"]}
    frozen["sha256"] = digest(frozen)
    target = audit / "preregistration.json"
    if target.exists() and json.loads(target.read_text())["sha256"] != frozen["sha256"]:
        raise ValueError("Existing preregistration differs")
    write_json(target, frozen)
    feature_meta = audit / "factor_construction.json"
    code_hash = digest([sha256_file(Path(m.__file__)) for m in (data, factors)])
    existing = json.loads(feature_meta.read_text()) if feature_meta.exists() else {}
    panel = root / "factors/factor_panel.parquet"
    if not args.resume or not panel.exists() or existing.get("factor_panel_sha256") != sha256_file(panel) or existing.get("implementation_sha256") != code_hash:
        built = data.materialize(project, root)
        write_json(feature_meta, {**built, "implementation_sha256": code_hash, "preregistration_sha256": frozen["sha256"]})
    if args.through == "features":
        return
    from core.round29.pipeline import finish
    finish(args, project, root)


if __name__ == "__main__":
    main()
