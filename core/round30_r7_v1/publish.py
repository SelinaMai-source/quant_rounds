"""Publish only the corrected branch code and permitted derived artifacts."""
import os
from pathlib import Path
import re
import subprocess

from core.round27.io import copy_file
from core.stock_readonly import sha256_file

from .baseline import read
from .contract import BASE, BASELINE_STRATEGY_ID, BRANCH, REPO, STAGES

CODE=[".gitignore","AGENTS.md","README.md","BRANCH_REPORT_INDEX.md","configs/baselines/aliases.yaml","configs/round30_r7_v1",
      "core/round7/risk.py","core/round30_r7_v1","scripts/run_round30_r7_v1.py","tests/test_round30_r7_v1.py"]
DOCS=["ROUND30_R7_V1_REPORT.md","REPRODUCE.md","baseline_identity.json","experiment_matrix.csv","factor_decisions.csv"]


def git(*args,env=None):
    return subprocess.check_output(["git","-C",str(REPO),*args],env=env,text=True).strip()


def push(root):
    if git("branch","--show-current")!=BRANCH or "SelinaMai-source/quant_rounds" not in git("remote","get-url","origin"):
        raise RuntimeError("Incorrect checkout for publishing corrected R7")
    git("merge-base","--is-ancestor",BASE,"HEAD")
    if git("diff","--cached","--name-only"):
        raise RuntimeError("An unexpected edit is already staged")
    remote=f"refs/heads/{BRANCH}"
    if git("ls-remote","--heads","origin",remote):
        git("fetch","origin",BRANCH)
        git("merge-base","--is-ancestor","FETCH_HEAD","HEAD")
    release=read(root/"audit/release.json")
    report=root/DOCS[0]
    if (release["main_accounts"]!=272 or release["model_references"]!=1080 or release["tests"]!="PASS"
        or release["research_baseline"]!=BASELINE_STRATEGY_ID or release["report_sha256"]!=sha256_file(report)):
        raise RuntimeError("Incomplete corrected R7 release")
    results=[root/x for x in DOCS]
    for folder in ("audit","factors","diagnostics",*STAGES):
        results.extend(f for f in (root/folder).iterdir() if f.is_file() and f.suffix in {".json",".csv",".png"}
                       and f.name!="r7_funnel.csv")
    listed={str(f.relative_to(root)) for f in results}
    for doc in (report,root/"REPRODUCE.md"):
        for link in re.findall(r"\]\(([^)]+)\)",doc.read_text()):
            if not link.startswith(("https:","http:")) and link.removeprefix("./") not in listed:
                raise RuntimeError(f"Report link is not in the permitted publication: {link}")
    disclosed=[]
    for f in results:
        if f.is_symlink() or f.stat().st_size>10_000_000:
            raise RuntimeError(f"Review publication artifact: {f.name}")
        dest=Path("result")/BRANCH/f.relative_to(root)
        copy_file(REPO/dest,f)
        disclosed.append(str(dest))
    prereg="configs/round30_r7_v1/preregistration.json"
    copy_file(REPO/prereg,root/"audit/preregistration.json")
    git("add","--",*CODE,*disclosed)
    staged=git("diff","--cached","--name-only").splitlines()
    for path in staged:
        if (path not in CODE and path not in disclosed and path not in (prereg,"configs/round30_r7_v1/REPRODUCE.md")
            and not (path.startswith("core/round30_r7_v1/") and path.endswith(".py"))):
            raise RuntimeError(f"Unexpected tracked path {path}")
    git("diff","--cached","--check")
    if staged:
        author,email=git("show","-s","--format=%an%n%ae",BASE).splitlines()
        env={**os.environ,"GIT_AUTHOR_NAME":author,"GIT_COMMITTER_NAME":author,"GIT_AUTHOR_EMAIL":email,"GIT_COMMITTER_EMAIL":email}
        git("commit","-m","Complete corrected Round30 native R7 two-phase research",env=env)
    git("push","-u","origin",f"HEAD:{remote}")
    expected=git("rev-parse","HEAD")
    git("fetch","origin",BRANCH)
    relative=f"result/{BRANCH}/{report.name}"
    if git("rev-parse","FETCH_HEAD")!=expected or git("rev-parse",f"FETCH_HEAD:{relative}")!=git("hash-object",relative):
        raise AssertionError("GitHub branch or report does not match the release")
    print(f"{BRANCH} {expected} {relative}",flush=True)
