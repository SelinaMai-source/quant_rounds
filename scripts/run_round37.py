"""Run the locked native core-pool experiment in a research worktree."""
import sys
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
PROJECT=REPO.parents[1]
sys.path[:0]=[str(REPO),str(REPO/"src"),str(PROJECT/"CoAlpha/.local/public-factor-v2/src")]
ROOT=PROJECT/"result/round37_core_pool"

if __name__=="__main__":
    from core.round37_core_pool.experiment import run, core_design
    run(REPO,ROOT,core_design())
