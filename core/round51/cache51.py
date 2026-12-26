"""Optional deterministic replay of already trained, exactly matching folds.

Only frozen ranks are reused. The account engine always executes all paths again.
"""

import numpy as np
import pandas as pd
from study51 import OUT, ROOT, PLAN, V, P50, RECENT, KEYS, check, sha, read, seal, LOCK


def recent():
    check(not LOCK.exists(), "development sealed")
    old = ROOT / "result/round50"
    a, b = read(old / "protocol.json"), read(PLAN)
    check(
        all(a[k] == b[k] for k in ["years", "seeds", "ties"])
        and a["models"] == b["profile"]
        and a["base"] == b["bases"],
        "model identity",
    )
    check(
        all(a["inputs"][k] == v for k, v in b["raw_development"].items()),
        "parent inputs",
    )
    orig = P50 / "simple_daily.parquet"
    check(sha(orig) == a["inputs"][orig.name], "source")
    keys = KEYS + RECENT
    pd.testing.assert_frame_equal(
        pd.read_parquet(orig, columns=keys),
        pd.read_parquet(V / "domestic.parquet", columns=keys),
        check_exact=True,
    )
    designs = read(old / "local_design.json")
    hashes = read(old / "local_models.json")
    matched = {}
    for name, d in read(OUT / "domestic_design.json").items():
        if name[2:-3] not in RECENT:
            continue
        p = P50 / name / "rank.npy"
        check(designs[name] == d and sha(p) == hashes[name], "score authentication")
        r = np.load(p)
        check(r.shape == (7, 49946) and np.isfinite(r).all(), "score frame")
        # Match the three original ensembles and deterministic ten. Never use the old
        # three individual-seed diagnostics as parent or child scores.
        file = V / name / "rank.npy"
        np.save(file, r[[0, 1, 2, 6]])
        matched[name] = {"prior": hashes[name], "current": sha(file)}
    check(len(matched) == 16, "cohort")
    seal(OUT / "identical_fold_replay.json", matched)
    return matched
