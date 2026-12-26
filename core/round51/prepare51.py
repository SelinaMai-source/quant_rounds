"""One approved VWAP-dispersion input, continued with the exact same minute convention."""

import numpy as np
import pandas as pd
from types import FunctionType
from common import U, KEYS, FIRST, END
from study51 import V, OUT, LOCK, TOP, read, seal, sha, check, base
from validate51 import STOP, LABEL, EXIT, commit_id, PANEL, PERMIT, CLOSE
from costs51 import divide

NAME = "price_cost_spread"


def only_spread(opening, high, low, close, volume, amount, cap):
    valid = (
        np.isfinite(amount).all(1)
        & np.isfinite(volume).all(1)
        & (amount >= 0).all(1)
        & (volume >= 0).all(1)
    )
    valid &= ((amount > 0) == (volume > 0)).all(1)
    shares = volume.sum(1)
    px = divide(amount, volume)
    avg = divide(amount.sum(1), shares)
    second = divide(np.nansum(px * amount, axis=1), shares)
    value = divide(np.sqrt(np.maximum(second - avg**2, 0)), avg)
    return pd.DataFrame({NAME: np.where(valid, value, np.nan)})


def additional(keys):
    import simple_micro as m

    scope = dict(vars(m), END=STOP, compute=only_spread)
    for k in ("align", "month", "build"):
        scope[k] = FunctionType(getattr(m, k).__code__, scope, k)
    return scope["build"](keys, TOP.parents[1])


def prepare():
    check(not CLOSE.exists() and not PERMIT.exists(), "already prepared")
    commit_id()
    lock = read(LOCK)
    check(lock["approved"] == ["A_price_cost_spread_P1"], "unapproved additions")
    for k, h in lock["artifacts"].items():
        check(sha(OUT / k) == h, "locked input")
    x = base()
    p = V / "costs.parquet"
    check(sha(p) == read(OUT / "costs_receipt.json")["sha256"], "factor prefix")
    train = pd.read_parquet(p, columns=KEYS + [NAME])
    check(train[KEYS].equals(x[KEYS]), "prefix")
    fields = read(U / "fields.json")
    cols = {fields[j - 1]: f"F{j:02}" for j in [2, 15, 18]}
    hi = pd.Timestamp("2025-12-31")
    panel = []
    for filename, begin, end in [
        ("pool_to2025.parquet", pd.Timestamp("2015-01-01"), hi - pd.Timedelta(days=1)),
        ("pool.parquet", hi, STOP),
    ]:
        panel.append(
            pd.read_parquet(
                U / filename,
                columns=KEYS + list(cols),
                filters=[("trade_date", ">=", begin), ("trade_date", "<=", end)],
            )
        )
    all_dates = (
        pd.concat(panel).rename(columns=cols).sort_values(KEYS, ignore_index=True)
    )
    all_dates.trade_date = all_dates.trade_date.astype("datetime64[ns]")
    check(
        not all_dates.duplicated(KEYS).any()
        and all_dates.trade_date.between(FIRST, hi, inclusive="left").sum() == 72770,
        "archive keys",
    )
    pd.testing.assert_frame_equal(
        all_dates.iloc[: len(x)],
        x[all_dates.columns],
        check_exact=True,
        check_dtype=False,
    )
    # F20 is retained on the old prefix for the identity check only. No new values are read.
    all_dates["F20"] = x.F20
    labels = pd.read_parquet(
        U / "pool.parquet",
        columns=KEYS + [EXIT, LABEL],
        filters=[
            ("trade_date", "<", pd.Timestamp("2026-01-01")),
            (EXIT, "<", pd.Timestamp("2026-01-01")),
        ],
    )
    labels.trade_date = labels.trade_date.astype("datetime64[ns]")
    frame = all_dates.merge(labels, how="left", on=KEYS, validate="1:1")
    frame.loc[: len(x) - 1, [EXIT, LABEL]] = x[[EXIT, LABEL]].combine_first(
        frame.loc[: len(x) - 1, [EXIT, LABEL]]
    )
    old = x[EXIT].notna()
    pd.testing.assert_frame_equal(
        frame.iloc[: len(x)].loc[old, [EXIT, LABEL]],
        x.loc[old, [EXIT, LABEL]],
        check_exact=True,
        check_dtype=False,
    )
    print("Locked prefix, panels", len(x), len(frame), flush=True)
    new = additional(frame.loc[frame.trade_date >= END, KEYS].reset_index(drop=True))
    joined = pd.concat([train, new], ignore_index=True)
    check(
        frame[KEYS].equals(joined[KEYS]) and not np.isinf(joined[NAME]).any(),
        "joined keys",
    )
    frame[NAME] = joined[NAME]
    frame.to_parquet(PANEL, index=False)
    seal(
        PERMIT,
        dict(
            approved=lock["approved"],
            sha256=sha(PANEL),
            lock_sha256=sha(LOCK),
            rows=len(frame),
            new_rows=len(new),
            observed=int(new[NAME].count()),
        ),
    )


if __name__ == "__main__":
    prepare()
