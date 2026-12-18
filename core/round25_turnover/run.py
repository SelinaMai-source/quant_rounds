"""Run the independent development study against a read-only historical setup."""

import os
import sys
from importlib import import_module
from pathlib import Path

for n in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[n] = "1"
sys.dont_write_bytecode = True
root = Path(__file__).resolve().parents[2]
source = Path(os.environ.get("HISTORICAL_RESEARCH_ROOT", root.parents[1])).resolve()
sys.path.insert(0, str(source))
import core

core.__path__.insert(0, str(root / "core"))
if __name__ == "__main__":
    stage = sys.argv[1]
    if stage not in ("inputs", "accounts", "analysis"):
        raise ValueError(stage)
    import_module("core.round25_turnover." + stage).main()
