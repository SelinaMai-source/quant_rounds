"""Verify the deterministic native paths without the optimized scheduling shortcut."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import pandas as pd
from study51 import V, D, OUT, PLAN, read, check, sha


def standard(code):
    import native as n

    d = V / code / "b3"
    frame = pd.read_parquet(d / "picks.parquet")
    score = np.load(V / code / "rank.npy")[3]
    # Independent stable tie resolution and schedule. No optimized schedule in this replay.
    ref = (
        n.P.assign(score=score)
        .sort_values(
            ["signal_date", "score", "instrument_id"], ascending=[True, False, True]
        )
        .groupby("signal_date")
        .head(3)
    )
    pd.testing.assert_frame_equal(
        ref.reset_index(drop=True),
        frame.reset_index(drop=True),
        check_exact=True,
        check_index_type=False,
    )
    result = n.run(frame)
    n.audit(result)
    for key in ["nav", "trades", "costs", "rejections"]:
        saved = pd.read_parquet(d / (key + ".parquet"))
        original = result[key].reset_index(drop=True)
        pd.testing.assert_frame_equal(saved.isna(), original.isna())
        pd.testing.assert_frame_equal(
            saved.astype(object).where(saved.notna(), None),
            original.astype(object).where(original.notna(), None),
            check_exact=True,
            check_dtype=False,
        )
    return dict(
        code=code,
        nav=len(result["nav"]),
        trades=len(result["trades"]),
        costs=len(result["costs"]),
        rejections=len(result["rejections"]),
        identical=True,
    )


def audit(stage):
    import native as n

    for name in ("base.parquet", "market.parquet"):
        check(sha(D / name) == read(PLAN)["raw_development"][name], "ledger input")
    n.V = D
    n.init()
    names = list(read(OUT / f"{stage}_design.json"))
    if not names:
        return
    with ProcessPoolExecutor(24, mp_context=mp.get_context("fork")) as pool:
        df = pd.DataFrame(pool.map(standard, names))
    df.to_csv(OUT / f"{stage}_replay.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "stage",
        choices=[
            "archive",
            "domestic",
            "alternative",
            "new",
            "costs",
            "flow",
            "context",
            "pressure",
            "participation",
        ],
    )
    audit(p.parse_args().stage)
