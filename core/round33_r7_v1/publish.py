"""Commit only audited derived files to the isolated Round33 branch."""
import os
from pathlib import Path
import re

from core.round27.io import copy_file
from core.round30_r7_v1.baseline import read
from core.round31_r7_v1.publish import git as _git
from core.stock_readonly import sha256_file

from .contract import BASE,BASELINE_STRATEGY_ID,BRANCH,REPO,STAGES
from .report import BRIEF,DOC

CODE=["README.md","BRANCH_REPORT_INDEX.md",".gitignore","core/round33_r7_v1","configs/round33_r7_v1",
      "scripts/run_round33_r7_v1.py","tests/test_round33_r7_v1.py"]
DOCS=[DOC,BRIEF,"REPRODUCE.md","sources.md","baseline_identity.json","experiment_matrix.csv","factor_decisions.csv"]


def git(*args,env=None):
    # The shared helper derives REPO from this worktree's import paths.
    return _git(*args,env=env)


def push(root):
    assert Path(git("rev-parse","--show-toplevel")).resolve()==REPO
    assert git("branch","--show-current")==BRANCH and "SelinaMai-source/quant_rounds" in git("remote","get-url","origin")
    git("merge-base","--is-ancestor",BASE,"HEAD")
    ref=f"refs/heads/{BRANCH}"
    if git("ls-remote","--heads","origin",ref):
        git("fetch","origin",BRANCH)
        git("merge-base","--is-ancestor","FETCH_HEAD","HEAD")
    if git("diff","--cached","--name-only"):
        raise RuntimeError("Review existing staged changes before release")
    release=read(root/"audit/release.json")
    assert release["baseline"]==BASELINE_STRATEGY_ID
    assert release["execution"]["counts"]=={"NATIVE_NEW":29,"VERIFIED_REFERENCE":26,"BLOCKED_DATA":16}
    assert read(root/"audit/tests.json")["status"]=="PASS" and read(root/"audit/native_reconciliation.json")["accounts"]==55
    verify=read(root/"audit/e0_parity.json")
    assert all(len(v)==4 and all(h["status"]=="EXACT" for h in v.values()) for v in verify.values())
    assert release["report_sha256"]==sha256_file(root/DOC) and release["brief_sha256"]==sha256_file(root/BRIEF)
    files=[root/f for f in DOCS]
    for group in ("audit","diagnostics","factors",*STAGES):
        files.extend(p for p in sorted((root/group).iterdir()) if p.is_file() and p.suffix in {".csv",".json",".png"})
    allowed={str(p.relative_to(root)) for p in files}
    for name in DOCS[:4]:
        for ref_path in re.findall(r"\]\(([^)]+)\)",(root/name).read_text()):
            if not ref_path.startswith(("https:","http:")) and ref_path not in allowed:
                raise RuntimeError(f"Broken report link: {ref_path}")
    staged=[]
    for p in files:
        if p.is_symlink() or p.stat().st_size>10_000_000:
            raise RuntimeError(f"Unexpected artifact: {p.name}")
        dest=Path("result")/BRANCH/p.relative_to(root)
        copy_file(REPO/dest,p)
        staged.append(str(dest))
    git("add","--",*CODE,*staged)
    paths=git("diff","--cached","--name-only").splitlines()
    for n in paths:
        assert n in staged or n in CODE or (n.startswith(f"core/{BRANCH}/") and n.endswith(".py")) or (
               n.startswith(f"configs/{BRANCH}/") and n.endswith((".md",".json")))
        assert all(f"/{block}/" not in n for block in ("data","cache","private","logs","books")) and not n.endswith(".parquet")
    git("-c","core.whitespace=cr-at-eol","diff","--cached","--check")
    if paths:
        n,e=git("show","-s","--format=%an%n%ae",BASE).splitlines()
        git("commit","-m","Complete Round33 R7 event research and native attribution",
            env={**os.environ,"GIT_AUTHOR_NAME":n,"GIT_AUTHOR_EMAIL":e,"GIT_COMMITTER_NAME":n,"GIT_COMMITTER_EMAIL":e})
    git("push","-u","origin",f"HEAD:{ref}")
    sha=git("rev-parse","HEAD")
    git("fetch","origin",BRANCH)
    assert git("rev-parse","FETCH_HEAD")==sha
    for p in (DOC,BRIEF):
        path=f"result/{BRANCH}/{p}"
        assert git("rev-parse",f"FETCH_HEAD:{path}")==git("hash-object",path)
    print(f"Verified GitHub {BRANCH} {sha}",flush=True)
