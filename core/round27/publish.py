"""Publish a validated Round 27 result to the requested GitHub branch."""

from __future__ import annotations

import ast
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

from ..paths import PROJECT_ROOT, RESULT_ROOT, STOCK_SRC
from .hermes import STOCK_TOOLS
from .io import ROOT, IncompleteInputs, write_json
from .replay import WEIGHTS_PATH, verify

REPOSITORY = Path("/data1/stock-mxy/research_publish/quant_rounds")
BASE = "feda6870a26f6efe5d722fd9c3b11130ca266d85"
BRANCH = "round27"
WORKTREE = PROJECT_ROOT / "research" / "round27_publish"


def _git(repo, *args, capture=False):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, text=True, capture_output=capture).stdout


def _code_closure():
    def paths(module):
        if module.split(".")[0] != "core":
            return []
        stem = Path(*module.split("."))
        return [path for path in (stem.with_suffix(".py"), stem / "__init__.py") if (PROJECT_ROOT / path).is_file()]

    pending = [Path("tools/run_round27.py")]
    visited = set()
    while pending:
        path = pending.pop()
        if path in visited:
            continue
        visited.add(path)
        for parent in path.parents:
            initializer = parent / "__init__.py"
            if parent.parts and parent.parts[0] == "core" and (PROJECT_ROOT / initializer).is_file():
                pending.append(initializer)
        package = ".".join(path.parent.parts)
        tree = ast.parse((PROJECT_ROOT / path).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    pending.extend(paths(alias.name))
            if isinstance(node, ast.ImportFrom):
                name = node.module or ""
                if node.level:
                    name = importlib.util.resolve_name("." * node.level + name, package)
                pending.extend(paths(name))
                for alias in node.names:
                    pending.extend(paths(f"{name}.{alias.name}"))
    return sorted(visited)


def _copy(source, relative):
    destination = WORKTREE / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def publish():
    prepared = ROOT / "prepared"
    verify(prepared)
    if _git(REPOSITORY, "ls-remote", "--heads", "origin", f"refs/heads/{BRANCH}", capture=True).strip():
        raise IncompleteInputs(f"远端 {BRANCH} 已存在，请核对该分支的提交")
    if not WORKTREE.exists():
        _git(REPOSITORY, "worktree", "add", "-b", BRANCH, str(WORKTREE), BASE)
    if _git(WORKTREE, "branch", "--show-current", capture=True).strip() != BRANCH:
        raise IncompleteInputs(f"工作树未检出 {BRANCH}")

    paths = _code_closure()
    for path in paths:
        _copy(PROJECT_ROOT / path, path)
    for source in sorted((STOCK_SRC / "first_board_hermes").glob("*.py")):
        path = Path("src/first_board_hermes") / source.name
        _copy(source, path)
        paths.append(path)
    for name in ("build_first_board_single_model_assets.py", "extract_first_board_microstructure_clickhouse.py"):
        path = Path("tools") / name
        _copy(STOCK_TOOLS / name, path)
        paths.append(path)
    weights = WEIGHTS_PATH.relative_to(PROJECT_ROOT)
    _copy(WEIGHTS_PATH, weights)
    paths.append(weights)

    # This allowlist contains strategy output and checksums. Raw provider files stay on the server.
    release = json.loads((ROOT / "run_manifest.json").read_text(encoding="utf-8"))
    for name in ("ROUND27_RESULTS.md", "run_manifest.json", "historical_parity.json", "acquisition_status.json",
                 "prepared/manifest.json", "prepared/option_coverage.json", "prepared/equity_coverage.json",
                 *(entry["path"] for entry in release["files"])):
        source = ROOT / name
        path = source.relative_to(PROJECT_ROOT)
        _copy(source, path)
        paths.append(path)
    for entry in release["models"]:
        source = RESULT_ROOT / entry["path"]
        path = source.relative_to(PROJECT_ROOT)
        _copy(source, path)
        paths.append(path)
    source_manifests = ["amazingdata", "hermes_archive", "hermes_supplement", "minutes"]
    manifest_path = Path("result/round27/SERVER_INPUTS.json")
    write_json(WORKTREE / manifest_path, {
        "root": str(ROOT / "inputs"),
        "sources": {name: json.loads((ROOT / "inputs" / name / "manifest.json").read_text(encoding="utf-8"))
                    for name in source_manifests},
        "server_command": "python tools/run_round27.py --stage all",
    })
    paths.append(manifest_path)
    _git(WORKTREE, "add", "--", *(str(path) for path in paths))
    if _git(WORKTREE, "diff", "--cached", "--name-only", capture=True).strip():
        _git(WORKTREE, "commit", "-m", "Publish Round 27 July–November 2026 backtests")
    commit = _git(WORKTREE, "rev-parse", "HEAD", capture=True).strip()
    _git(WORKTREE, "push", "-u", "origin", f"HEAD:refs/heads/{BRANCH}")
    remote = _git(WORKTREE, "ls-remote", "--heads", "origin", f"refs/heads/{BRANCH}", capture=True).split()
    if not remote or remote[0] != commit:
        raise RuntimeError("GitHub 分支提交校验失败")
    print(f"Published {BRANCH} {commit}")
