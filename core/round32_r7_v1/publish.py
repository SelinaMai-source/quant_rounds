"""Publish derived results with audited hashes on the requested branch."""
import os
import re
import subprocess
from pathlib import Path

from core.round27.io import copy_file
from core.round30_r7_v1.baseline import read
from core.stock_readonly import sha256_file

from .contract import BASE,BASELINE_STRATEGY_ID,BRANCH,REPO,STAGES

CODE=["README.md","BRANCH_REPORT_INDEX.md",".gitignore","core/round32_r7_v1","configs/round32_r7_v1",
      "scripts/run_round32_r7_v1.py","tests/test_round32_r7_v1.py"]
DOCS=["ROUND32_R7_V1_REPORT.md","BRIEF_FOR_MEETING.md","REPRODUCE.md","sources.md","availability_policy.md","baseline_identity.json","experiment_matrix.csv","factor_decisions.csv"]


def git(*args,env=None):
    return subprocess.check_output(["git","-C",str(REPO),*args],env=env,text=True).strip()


def push(root):
    if git("branch","--show-current")!=BRANCH or "SelinaMai-source/quant_rounds" not in git("remote","get-url","origin"):
        raise RuntimeError("Wrong branch or origin")
    git("merge-base","--is-ancestor",BASE,"HEAD")
    if git("diff","--cached","--name-only"):
        raise RuntimeError("Unexpected pre-staged files")
    ref=f"refs/heads/{BRANCH}"
    if git("ls-remote","--heads","origin",ref):
        git("fetch","origin",BRANCH)
        git("merge-base","--is-ancestor","FETCH_HEAD","HEAD")
    release=read(root/"audit/release.json")
    if (read(root/"audit/tests.json")["status"]!="PASS" or release["baseline"]!=BASELINE_STRATEGY_ID
        or read(root/"audit/native_reconciliation.json")["status"]!="PASS"
        or release["accounts"]["planned"]!=64 or release["report_sha256"]!=sha256_file(root/DOCS[0])
        or release["brief_sha256"]!=sha256_file(root/DOCS[1])):
        raise RuntimeError("Round32 verification is incomplete")
    files=[root/f for f in DOCS]
    for stage in ("audit","diagnostics","factors",*STAGES):
        files.extend(p for p in (root/stage).iterdir() if p.is_file() and p.suffix in {".csv",".json",".png"})
    allowed={str(p.relative_to(root)) for p in files}
    for name in DOCS[:4]:
        for path in re.findall(r"\]\(([^)]+)\)",(root/name).read_text()):
            if not path.startswith(("https:","http:")) and path not in allowed:
                raise RuntimeError(f"Missing report attachment {path}")
    staged=[]
    for f in files:
        if f.is_symlink() or f.stat().st_size>10_000_000:
            raise RuntimeError(f"Unexpected derived release artifact: {f.name}")
        dest=Path("result")/BRANCH/f.relative_to(root)
        copy_file(REPO/dest,f)
        staged.append(str(dest))
    git("add","--",*CODE,*staged)
    allowed_code={f"configs/{BRANCH}/{n}" for n in ("preregistration.json","sources.md","REPRODUCE.md","availability_policy.md")}
    for f in git("diff","--cached","--name-only").splitlines():
        if f not in CODE and f not in staged and f not in allowed_code and not (f.startswith(f"core/{BRANCH}/") and f.endswith(".py")):
            raise RuntimeError(f"Unexpected staged path {f}")
    names = set(git("diff","--cached","--name-only").splitlines())
    if any(any(f"/{x}/" in file for x in ("private","data","cache","books","logs")) or file.endswith(".parquet") for file in names):
        raise RuntimeError("Private data in the index")
    git("-c","core.whitespace=cr-at-eol","diff","--cached","--check")
    if git("diff","--cached","--name-only"):
        n,e=git("show","-s","--format=%an%n%ae",BASE).splitlines()
        git("commit","-m","Complete Round32 native R7 market and bond factor research",
            env={**os.environ,"GIT_AUTHOR_NAME":n,"GIT_AUTHOR_EMAIL":e,"GIT_COMMITTER_NAME":n,"GIT_COMMITTER_EMAIL":e})
    git("push","-u","origin",f"HEAD:{ref}")
    sha=git("rev-parse","HEAD")
    git("fetch","origin",BRANCH)
    assert git("rev-parse","FETCH_HEAD")==sha
    for fn in DOCS[:2]:
        file=f"result/{BRANCH}/{fn}"
        assert git("rev-parse",f"FETCH_HEAD:{file}")==git("hash-object",file)
    print(f"Verified GitHub {BRANCH} {sha}",flush=True)
