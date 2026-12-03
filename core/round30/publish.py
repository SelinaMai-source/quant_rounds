"""Publish verifiable aggregate artifacts on the existing Round30 worktree."""

import json
import os
import subprocess

from core.round27.io import copy_file
from core.stock_readonly import sha256_file

from .contract import BASE, COSTS, REPO, S0, STAGES


def git(*args, env=None):
    return subprocess.check_output(["git", "-C", str(REPO), *args], env=env, text=True).strip()


SOURCE = ["README.md", ".gitignore", "core/round30", "core/round28/analysis.py", "core/round28/data.py",
          "core/round29/data.py", "scripts/run_round30.py", "tests/test_round30.py", "configs/round30"]
ROOT_FILES = ["README.md", "REPRODUCE.md", "ROUND30_REPORT.md", "factor_decisions.csv"]
AUDITS = ("accounts.json","data_requirements.json","preregistration.json","v1_identity.json","v1_forward.json",
          "legacy_reproduction.json","legacy_prediction_parity.csv","legacy_fold_parity.csv","seal_source_recheck.json",
          "seal_correction_prediction_comparison.csv","daily_factor_inputs.json","minute_factor_inputs.json",
          "minute_partitions.csv","factors.json","fit.json","matched_folds.csv","models.csv","seed_rank_agreement.csv",
          "pending_labels.csv","full_market_breadth.csv","full_market_execution.json","private_ledger_manifest.csv",
          "seed_account_sensitivity.json","release_verification.json","diagnostic_evidence.json","tests.json")
STAGE = ("all_fee_period_returns.csv","analysis_verification.json","book_index.json","concentration.csv","corporate_reference_gap_audit.csv",
         "cost_scenarios.csv","daily_nav.csv","drawdown.png","economic_gate.csv","lot_attribution.csv","monthly_returns.csv",
         "nav.png","noise_paired_bootstrap.json","paired_bootstrap.csv","private_matched_lot_index.csv","realized_cost_attribution.csv",
         "realized_fee_verification.csv","spa.json","summary.csv","trade_attribution.csv","yearly_returns.csv")
FACTOR = ["account_factor_coverage.csv", "redundancy.csv"] + [
    f"{name}_{period}.csv" for name in ("factor_evidence","quintiles","missing") for period in ("stage","year","month")]


def push(root):
    if git("branch","--show-current")!="round30" or "SelinaMai-source/quant_rounds" not in git("remote","get-url","origin"):
        raise RuntimeError("Round30 worktree or remote mismatch")
    git("merge-base","--is-ancestor",BASE,"HEAD")
    branch = "refs/heads/round30"
    remote = git("ls-remote","--heads","origin",branch)
    if remote:
        git("fetch","origin","round30")
        git("merge-base","--is-ancestor","FETCH_HEAD","HEAD")
    status = json.loads((root/"audit/release_verification.json").read_text())
    if json.loads((root/"audit/tests.json").read_text())["status"] != "PASS":
        raise RuntimeError("The Round30 verification tests did not pass")
    if status["main_accounts"] != 96 or status["report_sha256"] != sha256_file(root/"ROUND30_REPORT.md"):
        raise RuntimeError("Round30 completed-account or report verification failed")
    if git("diff","--cached","--name-only"):
        raise RuntimeError("Unexpected pre-staged edits")
    names = ROOT_FILES + [f"audit/{name}" for name in AUDITS]
    for optional in ("audit/seed_account_sensitivity.csv","audit/seal_correction_prediction_comparison.csv"):
        if (root/optional).is_file():
            names.append(optional)
    names.extend(f"factors/{name}" for name in FACTOR)
    for stage in STAGES:
        names.extend(f"{stage}/{name}" for name in STAGE)
        names.extend(f"{stage}/daily_nav_{fee}.csv" for fee in COSTS if fee!=S0)
    prefix = "result/round30"
    tracked = [f"{prefix}/{name}" for name in names]
    for name, target in zip(names,tracked,strict=True):
        source = root/name
        if source.stat().st_size > 10_000_000:
            raise RuntimeError(f"Review large aggregate {name}")
        copy_file(REPO/target,source)
    copy_file(REPO/"configs/round30/preregistration.json",root/"audit/preregistration.json")
    git("add","--",*SOURCE,*tracked)
    staged = git("diff","--cached","--name-only").splitlines()
    configs = {"configs/round30/REPRODUCE.md","configs/round30/preregistration.json"}
    for path in staged:
        if path not in tracked and path not in SOURCE and path not in configs and not (
            path.startswith("core/round30/") and path.endswith(".py")
        ):
            raise RuntimeError(f"Unexpected staged file {path}")
    git("-c","core.whitespace=cr-at-eol","diff","--cached","--check")
    if staged:
        name,email = git("show","-s","--format=%an%n%ae",BASE).splitlines()
        env = {**os.environ,"GIT_AUTHOR_NAME":name,"GIT_COMMITTER_NAME":name,
               "GIT_AUTHOR_EMAIL":email,"GIT_COMMITTER_EMAIL":email}
        git("commit","-m","Complete Round30 native v1 factor backtests",env=env)
    git("push","-u","origin",f"HEAD:{branch}")
    sha = git("rev-parse","HEAD")
    git("fetch","origin","round30")
    if git("rev-parse","FETCH_HEAD")!=sha:
        raise AssertionError("Remote branch SHA differs")
    report = f"{prefix}/ROUND30_REPORT.md"
    if git("rev-parse",f"FETCH_HEAD:{report}")!=git("hash-object",report):
        raise AssertionError("Remote report differs")
    print(f"GitHub round30 {sha} {report}",flush=True)
