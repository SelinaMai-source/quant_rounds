"""Only reviewed derived results, metadata, source and documentation are published."""

import os
from pathlib import Path
import subprocess

from core.round27.io import copy_file
from core.stock_readonly import sha256_file

from .contract import BASE, REPO, STAGES

AUDITS = (
    "data_manifest.json", "source_files.csv", "minute_definition.json", "minute_prediction_impact.csv",
    "minute_sample_sources.csv", "preregistration.json", "factor_recompute.json", "recovery.json",
    "market_daily_coverage.csv", "open_information_audit.json", "extension_label_audit.json",
    "execution_experiments.json", "model_hashes.csv", "private_ledger_manifest.csv", "verification.json",
    "tests.json", "reference_parity.json", "share_recovery_comparison.json", "pending_labels.csv", "run_record.json",
)
FACTOR_TABLES = (
    "factor_evidence.csv", "factor_ic_daily_rolling.csv", "training_correlations.csv", "annual_redundancy.csv",
    "formula_equivalence.json", "quintile_and_top_tail.csv", "head_oof.csv",
    "F1_missing_reasons.csv", "F2_missing_reasons.csv", "F3_missing_reasons.csv",
)
STAGE_TABLES = (
    "summary.csv", "cost_scenarios.csv", "cost_attribution.csv", "trade_attribution.csv", "daily_nav.csv",
    "yearly_returns.csv", "monthly_returns.csv", "conditional_summary.csv", "concentration.csv",
    "paired_bootstrap.csv", "spa.json", "economic_gate.csv", "nav.png", "drawdown.png",
)
SOURCE = [
    ".gitignore", "configs/round28", "core/round28", "core/local_executor.py", "scripts/run_round28.py",
    "src/first_board_hermes/baseline.py", "src/first_board_hermes/fixed_sleeve_backtest.py",
    "baseline_v5_audit/factor_formulas.md", "baseline_v5_audit/factor_source_lineage.json",
    "baseline_v5_audit/factor_registry.csv", "baseline_v5_audit/factor_transfer_precheck.csv",
    "baseline_v5_audit/second_to_third_factor_mapping.csv", "tests/test_round28.py",
]


def git(*args, env=None):
    return subprocess.check_output(["git", "-C", str(REPO), *args], env=env, text=True).strip()


def publish(root):
    branch = git("branch", "--show-current")
    if branch != "round28" and not branch.startswith("round28-"):
        raise RuntimeError("Publishing requires the isolated Round 28 branch")
    if git("merge-base", "HEAD", "origin/round27") != BASE:
        raise RuntimeError("The Round 28 merge base does not match the frozen Round 27 source")
    if "SelinaMai-source/quant_rounds" not in git("remote", "get-url", "origin"):
        raise RuntimeError("Unexpected GitHub repository")
    if git("diff", "--cached", "--name-only"):
        raise RuntimeError("There are staged changes in the publishing worktree")
    reviewed = ["ROUND28_REPORT.md", "REPRODUCE.md", "stage1_2018_2025/MONTHLY_RETURNS.md"]
    reviewed += [f"audit/{name}" for name in AUDITS]
    reviewed += [f"factors/{name}" for name in FACTOR_TABLES]
    reviewed += [f"{stage}/{name}" for stage in STAGES for name in STAGE_TABLES]
    prefix = Path("result/round28")
    result = REPO / prefix
    for name in reviewed:
        copy_file(result / name, root / name)
    files = [*SOURCE, *(str(prefix / name) for name in reviewed)]
    git("add", "--", *files)
    pending = git("diff", "--cached", "--name-only").splitlines()
    allowlist = set(files)
    prefixes = ("configs/round28/", "core/round28/")
    for name in pending:
        path = REPO / name
        allowed = name in allowlist or name.startswith(prefixes) and path.suffix in {".json", ".py"}
        if not allowed or path.suffix in {".parquet", ".tsv", ".log", ".env"}:
            raise RuntimeError(f"Unexpected staged file {name}")
        if path.stat().st_size > 10_000_000:
            raise RuntimeError(f"Review large staged file {name}")
    git("-c", "core.whitespace=cr-at-eol", "diff", "--cached", "--check")
    if pending:
        name, email = git("show", "-s", "--format=%an%n%ae", BASE).splitlines()
        author = {**os.environ, "GIT_AUTHOR_NAME": name, "GIT_AUTHOR_EMAIL": email,
                  "GIT_COMMITTER_NAME": name, "GIT_COMMITTER_EMAIL": email}
        git("commit", "-m", "Run Round 28 two-stage factor increment backtests", env=author)
    remote = git("ls-remote", "--heads", "origin", f"refs/heads/{branch}")
    if remote:
        old = remote.split()[0]
        git("merge-base", "--is-ancestor", old, "HEAD")
    git("push", "-u", "origin", f"HEAD:refs/heads/{branch}")
    sha = git("rev-parse", "HEAD")
    remote_sha = git("ls-remote", "--heads", "origin", f"refs/heads/{branch}").split()[0]
    if sha != remote_sha:
        raise RuntimeError("GitHub branch SHA does not equal the verified local commit")
    git("fetch", "origin", branch)
    path = str(prefix / "ROUND28_REPORT.md")
    if git("rev-parse", f"FETCH_HEAD:{path}") != git("hash-object", path):
        raise RuntimeError("GitHub report blob differs from the local report")
    print(f"GitHub {branch} {sha} {sha256_file(result / 'ROUND28_REPORT.md')}", flush=True)
