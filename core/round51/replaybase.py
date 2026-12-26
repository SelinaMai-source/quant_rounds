"""Recover the exact four A/P1 score streams without retraining or loading returns.

archive_keys() is the index for archive_rank().  Rows 0..2 of the returned
matrix are the three frozen 50-seed means. Row 3 is the ten-seed mean.
Execute this module to check the archived daily Top 3 for all four streams.
"""

import hashlib
import numpy as np
import pandas as pd

from study51 import V, END, FIRST, KEYS, TIES, check, ensemble, sha

ANCHOR = "A_BASE_P1"
UNTIL = pd.Timestamp("2025-12-30")
KEY_DIGEST = "3cc261d7b64cd4c05a6a06ef56995c6a75abd2004715a4584ac83fb52f238a43"
DEV_DIGEST = "1293b584fc96e956b5018b4e0f38a526c0e6233b850d9d0d2d657f33d1326924"


def archive_keys():
    """Return ordered event keys only, including the last signal day."""
    keys = pd.read_parquet(
        V / "approved.parquet",
        columns=KEYS,
        filters=[("trade_date", ">=", FIRST), ("trade_date", "<=", UNTIL)],
    ).sort_values(KEYS, ignore_index=True)
    check(len(keys) == 72770 and keys.trade_date.nunique() == 1941, "history shape")
    check(
        keys.trade_date.between(FIRST, UNTIL).all() and not keys.duplicated().any(),
        "history dates",
    )
    payload = keys.to_csv(index=False, date_format="%Y-%m-%d").encode()
    check(hashlib.sha256(payload).hexdigest() == KEY_DIGEST, "event order changed")
    return keys


def _year_scores(year, dates):
    check(year in (2023, 2024, 2025), "history only")
    parts = []
    for off in range(0, 150, 10):
        src = V / "validated51" / ANCHOR / f"r_{year}_{off}.npz"
        with np.load(src, allow_pickle=False) as saved:
            z = saved["scores"]
        if year == 2025:
            # The validation fold also predicts 43 observations beyond the last
            # eligible 2025 signal day. Keep the prefix identified by event keys.
            check(z.shape == (10, len(dates) + 43), "terminal score block")
            z = z[:, : len(dates)]
        check(
            z.shape == (10, len(dates))
            and np.isfinite(z).all()
            and ((z > 0) & (z <= 1)).all(),
            f"invalid score block {year}/{off}",
        )
        parts.append(z)
    z = np.concatenate(parts, axis=0)
    return np.vstack([z.reshape(3, 50, -1).mean(axis=1), ensemble(z[:10], dates)])


def archive_rank():
    """Return a read-only (4,72770) array in archive_keys() order."""
    keys = archive_keys()
    path = V / ANCHOR / "rank.npy"
    check(sha(path) == DEV_DIGEST, "development rank identity")
    prefix = np.load(path, allow_pickle=False)
    before = keys.trade_date < END
    check(
        prefix.shape == (4, before.sum()) and before.sum() == 49946, "development keys"
    )
    parts = [prefix]
    for year in (2023, 2024, 2025):
        in_year = keys.trade_date.dt.year == year
        t = keys.loc[in_year, "trade_date"].to_numpy()
        z = _year_scores(year, t)
        if year == 2023:
            old_rows = in_year[before].to_numpy()
            check(
                np.array_equal(z[:, t < END.to_datetime64()], prefix[:, old_rows]),
                "2023 overlap",
            )
            z = z[:, t == END.to_datetime64()]
            check(z.shape == (4, 40), "year-end signal coverage")
        parts.append(z)
    scores = np.concatenate(parts, axis=1)
    check(scores.shape == (4, len(keys)) and np.isfinite(scores).all(), "archive ranks")
    check(
        hashlib.sha256(scores.tobytes(order="C")).hexdigest()
        == "e6c38c8f289ceeafbccccba5598bd5fc76d5196b885a046885acdf9640fb7b3e",
        "verified history ranks changed",
    )
    scores.flags.writeable = False
    return scores


def verify_picks(keys, scores):
    """Replay the stored tie-0 selection, then restore the native execution order."""
    check(TIES[0] == 735100, "archived tie seed")
    tie = np.random.default_rng(TIES[0]).random(len(keys))
    matches = []
    for g, s in enumerate(scores):
        # At each date use the tie stream only to determine membership.
        # The original executor orders tied picks by identifier after selection.
        ranked = keys.rename(columns={"trade_date": "signal_date"}).assign(score=s)
        if g < 3:
            ranked = ranked.assign(tie=tie)
        keep = (
            ranked.sort_values(
                ["signal_date", "score", "tie" if g < 3 else "instrument_id"],
                ascending=[True, False, True],
            )
            .groupby("signal_date", sort=False)
            .head(3)
        )
        cols = ["signal_date", "instrument_id", "score"]
        got = keep[cols].sort_values(
            ["signal_date", "score", "instrument_id"],
            ascending=[True, False, True],
            ignore_index=True,
        )
        ref = pd.read_parquet(
            V / "validated51" / "history" / ANCHOR / f"b{g}" / "picks.parquet",
            columns=cols,
            filters=[("signal_date", ">=", FIRST), ("signal_date", "<=", UNTIL)],
        ).reset_index(drop=True)
        check(len(ref) == 3 * 1941, "reference picks")
        pd.testing.assert_frame_equal(
            got, ref, check_exact=True, check_index_type=False
        )
        matches.append(len(ref))
    check(len(matches) == 4, "all archives")
    return matches


if __name__ == "__main__":
    x = archive_rank()
    print(
        "shape",
        x.shape,
        "matching selections",
        verify_picks(archive_keys(), x),
        "rank SHA-256",
        hashlib.sha256(x.tobytes(order="C")).hexdigest(),
    )
