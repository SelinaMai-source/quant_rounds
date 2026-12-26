"""Independent themes from pre-event 60-session comovement of same-day names."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from study51 import OUT, V, KEYS, END, FIRST, base, check, seal, sha

NAMES = {
    "peer_corr60": "当日其他事件股中与本股过去 60 日涨跌幅的最高相关系数",
    "peer_breadth": "本股与同日其余事件股历史正相关系数的均方",
    "leader_runup": "本股过去 20 日累计收益减最相近同日事件股前 20 日累计收益",
    "leader_liquidity": "本股前 20 日平均成交额相对最近邻的对数比",
    "leader_open": "本股事件当天开盘收益减最近邻事件当天开盘收益",
    "leader_surprise": "本股当日相对前 20 日放量倍数与最近邻放量倍数之比",
    "relative_strength": "前 20 日涨幅减当日同池其他股票的历史涨幅中位数",
    "peer_overnight": "过去 20 日涨幅中隔夜累计对数收益减日内累计对数收益",
}


def board(z, r, opening, amt):
    # Each input has 61 columns ending in T. Corr and momentum exclude T.
    valid = np.flatnonzero(
        np.isfinite(r[:, :-1]).all(1) & (np.std(r[:, :-1], axis=1) > 0)
    )
    out = np.full((len(z), len(NAMES)), np.nan)
    if len(valid) < 2:
        return out
    h = r[valid, :-1]
    a = amt[valid]
    corr = np.corrcoef(h)
    np.fill_diagonal(corr, -np.inf)
    i = corr.argmax(1)
    run = np.prod(1 + h[:, -20:], axis=1) - 1
    avg = a[:, -21:-1].mean(1)
    rel = a[:, -1] / avg
    price = opening[valid, -1]
    drift = 2 * np.log1p(opening[valid, -21:-1]).sum(1) - np.log1p(run)
    cross = np.broadcast_to(run, corr.shape).copy()
    np.fill_diagonal(cross, np.nan)
    out[valid] = np.column_stack(
        [
            corr.max(1),
            np.square(np.maximum(corr, 0)).sum(1) / (len(valid) - 1),
            run - run[i],
            np.log(avg / avg[i]),
            price - price[i],
            rel / rel[i],
            run - np.nanmedian(cross, axis=1),
            drift,
        ]
    )
    return out


def calculate(keys, bars):
    days = pd.DatetimeIndex(bars.trade_date.unique()).sort_values()
    ids = pd.Index(bars.instrument_id.unique()).union(
        keys.instrument_id.unique(), sort=False
    )
    loc = np.zeros((len(ids), len(days)), dtype=np.int32)
    loc[ids.get_indexer(bars.instrument_id), days.get_indexer(bars.trade_date)] = (
        np.arange(1, len(bars) + 1)
    )
    check(np.count_nonzero(loc) == len(bars), "unique dates")
    t = days.get_indexer(keys.trade_date)
    check(t.min() >= 60, "warmup")
    ix = loc[
        ids.get_indexer(keys.instrument_id)[:, None], t[:, None] - np.arange(60, -1, -1)
    ]

    def get(k):
        return np.r_[np.nan, bars[k].to_numpy(float)][ix]

    valid = (
        (get("paused") == 0)
        & (get("amount") > 0)
        & (get("close") > 0)
        & (get("open") > 0)
        & (get("pre_close") > 0)
    )
    ref = np.where(valid, get("pre_close"), np.nan)
    r = get("close") / ref - 1
    gap = get("open") / ref - 1
    amt = np.where(valid, get("amount"), np.nan)
    out = np.full((len(keys), len(NAMES)), np.nan)
    for positions in keys.groupby("trade_date", sort=False).indices.values():
        out[positions] = board(positions, r[positions], gap[positions], amt[positions])
    return keys.assign(**dict(zip(NAMES, out.T)))


def generate(keys, root, stop):
    history = []
    result = []
    for y in range(keys.trade_date.min().year - 1, keys.trade_date.max().year + 1):
        path = sorted((root / "daily_raw" / f"year={y}").rglob("*.parquet"))
        z = pq.read_table(
            path,
            partitioning=None,
            columns=KEYS + ["open", "close", "pre_close", "amount", "paused"],
            filters=[("trade_date", "<=", stop.date())],
        ).to_pandas(date_as_object=False)
        z.trade_date = z.trade_date.astype("datetime64[ns]")
        history = (history + [z])[-2:]
        p = keys[keys.trade_date.dt.year == y]
        if len(p):
            result.append(calculate(p, pd.concat(history, ignore_index=True)))
    return pd.concat(result, ignore_index=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=Path, required=True)
    x = base()[KEYS]
    df = generate(x, p.parse_args().snapshot, END)
    check(df[KEYS].equals(x) and not np.isinf(df[list(NAMES)]).any().any(), "as of T")
    path = V / "context.parquet"
    df.to_parquet(path, index=False)
    seal(
        OUT / "context_receipt.json",
        dict(
            fields=list(NAMES),
            definition=NAMES,
            sha256=sha(path),
            count=df.loc[df.trade_date >= FIRST, list(NAMES)].count().to_dict(),
        ),
    )
