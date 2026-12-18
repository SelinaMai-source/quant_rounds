"""Use the same read-only shared research dependencies as the locked comparator."""

import os
import sys
from pathlib import Path

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
repo = Path(__file__).resolve().parents[1]
source = Path(os.environ.get("HISTORICAL_RESEARCH_ROOT", repo.parents[1])).resolve()
if not (source / "result/round22_3/data/five_candidate.parquet").is_file():
    raise RuntimeError("Set HISTORICAL_RESEARCH_ROOT to the read-only research installation")
sys.path.insert(0, str(source))
import core

core.__path__.insert(0, str(repo / "core"))
if __name__ == "__main__":
    from importlib import import_module

    stage = sys.argv.pop(1)
    if stage not in {
        "data",
        "models",
        "accounts",
        "screen",
        "stats",
        "controls",
        "diagnostics",
    }:
        raise ValueError(stage)
    import_module("core.round25." + stage).main()
