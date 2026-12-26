"""As-of-close projections. Each column uses exchange sessions, not event rows."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from common import check, sha, seal, KEYS, FIRST, END, parquet

FIELDS = [
    "hist_limit_cnt_120d",
    "hist_limit_premium_250d",
    "dist_to_120d_high",
    "vol_ratio_5_60",
]
DAY, ID = KEYS


def load(root, table, y, columns):
    check(2013 <= y <= 2023, "partition")
    paths = sorted((root / table / f"year={y}").rglob("*.parquet"))
    check(paths, "missing partition")
    t = pq.read_table(
        paths,
        columns=[DAY, *columns],
        partitioning=None,
        filters=[(DAY, "<=", END.date())],
        use_threads=False,
    ).to_pandas()
    t[DAY] = t[DAY].astype("datetime64[ns]")
    check(t[DAY].dt.year.eq(y).all() and t[DAY].le(END).all(), "clock")
    return t


def calculate(b, keys, days):
    names = pd.Index(keys[ID].unique())
    b = b[b[ID].isin(names)]
    loc = np.zeros((len(names), len(days)), dtype=np.int32)
    idx = days.get_indexer(b[DAY])
    check((idx >= 0).all() and not b.duplicated(KEYS).any(), "bars")
    loc[names.get_indexer(b[ID]), idx] = np.arange(1, len(b) + 1)
    t = days.get_indexer(keys[DAY])
    check((t >= 250).all(), "calendar warmup")
    history = loc[names.get_indexer(keys[ID])[:, None], t[:, None] - np.arange(250, -1, -1)]

    def get(name):
        return np.r_[np.nan, b[name].to_numpy(dtype=float, na_value=np.nan)][history]

    cap, close, opened, ref, paused, amount, high, factor = (
        get(k)
        for k in [
            "limit_up",
            "close",
            "open",
            "pre_close",
            "paused",
            "amount",
            "high",
            "adjustment_factor",
        ]
    )
    traded = (paused == 0) & (amount > 0) & (close > 0)
    hit = traded & (cap > 0) & (np.abs(close - cap) <= 0.00500001)
    complete = (paused == 1) | traded
    prior = np.s_[:, -121:-1]
    count = hit[prior].sum(axis=1).astype(float)
    count[~complete[prior].all(axis=1)] = np.nan
    # For a limit close at e <= T-1, only the next exchange session through T is known.
    mature = hit[:, :-1] & traded[:, 1:] & (opened[:, 1:] > 0) & (ref[:, 1:] > 0)
    gap = np.divide(opened[:, 1:], ref[:, 1:], out=np.ones(mature.shape), where=mature) - 1
    premium = np.divide(
        gap.sum(1),
        mature.sum(1),
        out=np.full(len(keys), np.nan),
        where=(mature.sum(1) > 0) & complete.all(1),
    )
    adjusted = np.where(traded & (factor > 0) & (high > 0), high * factor, 0.0)
    peak = adjusted[prior].max(1)
    valid = (
        complete[prior].all(1)
        & ((paused[prior] == 1) | (adjusted[prior] > 0)).all(1)
        & (peak > 0)
        & traded[:, -1]
        & (factor[:, -1] > 0)
    )
    distance = (
        np.divide(
            close[:, -1] * factor[:, -1], peak, out=np.full_like(peak, np.nan), where=valid
        )
        - 1
    )
    # A paused exchange day contributes zero amount. A missing session is not a zero.
    gross = np.where(traded, amount, 0.0)[:, -61:-1]
    denom = gross.mean(1)
    ratio = np.divide(
        gross[:, -5:].mean(1),
        denom,
        out=np.full_like(denom, np.nan),
        where=complete[:, -61:-1].all(1) & (denom > 0),
    )
    out = keys.copy()
    out[FIELDS] = np.column_stack([count, premium, distance, ratio])
    return out


def build(root, base, out):
    keys = parquet(base, KEYS)
    cal = []
    history = []
    results = []
    for y in range(2013, 2024):
        dates = load(root, "trade_calendar", y, ["exchange"])
        a, b = [
            pd.DatetimeIndex(dates.loc[dates.exchange.eq(s), DAY]).sort_values()
            for s in ("XSHG", "XSHE")
        ]
        check(a.equals(b) and a.is_unique, "exchange sessions")
        cal.append(a)
        raw = load(
            root,
            "daily_raw",
            y,
            [ID, "open", "high", "close", "pre_close", "paused", "amount", "limit_up"],
        )
        adj = load(root, "daily_post_adjusted", y, [ID, "adjustment_factor"])
        check(raw[KEYS].equals(adj[KEYS]), "adjustment alignment")
        raw["adjustment_factor"] = adj.adjustment_factor
        history = (history + [raw])[-3:]
        if y < 2015:
            continue
        dates = pd.DatetimeIndex(np.concatenate(cal[-3:]))
        z = keys[keys[DAY].dt.year == y]
        r = calculate(pd.concat(history, ignore_index=True), z, dates)
        results.append(r)
        print(y, len(r), r[FIELDS].count().tolist(), flush=True)
    x = pd.concat(results, ignore_index=True)
    check(x[KEYS].equals(keys) and not np.isinf(x[FIELDS]).any().any(), "aligned")
    file = out / "private" / "simple_daily.parquet"
    x.to_parquet(file, index=False)
    seal(
        out / "simple_daily_audit.json",
        dict(
            rows=len(x),
            base=sha(base),
            sha256=sha(file),
            latest=x.trade_date.max(),
            dev_coverage=x.loc[x.trade_date >= FIRST, FIELDS].count().to_dict(),
            latest_allowed_session=END,
            first_warmup_year=2013,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["snapshot", "base", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    build(args.snapshot, args.base, args.out)
