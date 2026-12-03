"""Publish only the reviewed research deltas and aggregate artifacts."""

import os
from pathlib import Path

from core.round27.io import copy_file
from core.round28.contract import REPO, STAGES
from core.round28.publish import git


def publish(root, branch, base):
    if git("branch", "--show-current") != branch or "SelinaMai-source/quant_rounds" not in git("remote", "get-url", "origin"):
        raise RuntimeError("Unexpected repository or research branch")
    if git("diff", "--cached", "--name-only"):
        raise RuntimeError("Unexpected pre-staged files")
    if base is None:
        base = git("rev-parse", "origin/round28.1")
    git("merge-base", "--is-ancestor", base, "HEAD")
    if branch == "round28.1":
        code = ["core/round28_1", "scripts/run_round28_1.py", "tests/test_round28_1.py", ".gitignore",
                "core/local_executor.py", "src/first_board_hermes/fixed_sleeve_backtest.py"]
    else:
        code = ["core/round29", "scripts/run_round29.py", "tests/test_round29.py",
                "core/round28/train.py", "core/round28/analysis.py", "core/round28/report.py"]
    relative = Path("result") / root.name
    allowed = {".md", ".csv", ".json", ".png"}
    results = [p for p in root.iterdir() if p.is_file() and p.suffix in allowed]
    for zone in ("audit", "diagnostics", "factors", *STAGES):
        folder = root / zone
        if folder.is_dir():
            results.extend(p for p in folder.iterdir() if p.is_file() and p.suffix in allowed)
    for file in results:
        if file.stat().st_size > 10_000_000 or file.is_symlink():
            raise RuntimeError(f"Unexpected publish artifact size or link: {file.name}")
        copy_file(REPO / relative / file.relative_to(root), file)
    paths = [str(relative / f.relative_to(root)) for f in results]
    git("add", "--", *code, *paths)
    staged = git("diff", "--cached", "--name-only").splitlines()
    for path in staged:
        if path in paths or path in code or any(path.startswith(p + "/") and Path(path).suffix == ".py" for p in code):
            continue
        raise RuntimeError(f"Unexpected staged artifact: {path}")
    git("-c", "core.whitespace=cr-at-eol", "diff", "--cached", "--check")
    if staged:
        name, email = git("log", "-1", "--format=%an%n%ae", base).splitlines()
        env = {**os.environ, "GIT_AUTHOR_NAME": name, "GIT_COMMITTER_NAME": name,
               "GIT_AUTHOR_EMAIL": email, "GIT_COMMITTER_EMAIL": email}
        git("commit", "-m", f"Complete {branch} research and native account diagnostics", env=env)
    remote = git("ls-remote", "--heads", "origin", branch)
    if remote:
        git("merge-base", "--is-ancestor", remote.split()[0], "HEAD")
    git("push", "-u", "origin", f"HEAD:refs/heads/{branch}")
    sha = git("rev-parse", "HEAD")
    git("fetch", "origin", branch)
    if git("rev-parse", "FETCH_HEAD") != sha:
        raise AssertionError("Remote SHA differs")
    report = next(path for path in paths if path.endswith("_REPORT.md"))
    if git("rev-parse", f"FETCH_HEAD:{report}") != git("hash-object", report):
        raise AssertionError("Remote report differs")
    print(f"GitHub {branch} {sha} {report}", flush=True)
