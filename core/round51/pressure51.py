"""Daily supply, gap absorption, and turnover in sessions strictly before or on the event."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from study51 import OUT, V, TOP, KEYS, END, base, check, seal, sha

ROOT = TOP.parents[1] / "data/datasets/hermes-cn-a-2010-20260724-v7-all-features"
SIGN = {
    "adverse_gap_absorption": 1,
    "late_chasers": -1,
    "down_cash_fraction": -1,
    "closing_recovery": 1,
    "prior_selloff_volume": 1,
    "void_above": 1,
    "retail_tick": -1,
    "range_participation": 1,
    "overnight_reversal": 1,
    "reversal_asymmetry": 1,
    "liquidity_slope": -1,
    "gap_in_range": 1,
}


def rat(a, b):
    return np.divide(a, b, out=np.full(np.shape(a), np.nan), where=b > 0)


def indicators(op, hi, lo, close, ref, cash):
    ret = close / ref - 1
    jump = op / ref - 1
    h = hi / ref - 1
    low_return = lo / ref - 1
    intr = close / op - 1
    w = slice(-21, -1)
    turnover = cash[:, w]
    turnover_sum = turnover.sum(1)
    d = intr[:, w]
    g = jump[:, w]
    spread = h - low_return
    v = (hi[:, w] + lo[:, w] - close[:, w] * 2) / ref[:, w]
    y = rat(np.sum(turnover * np.abs(d), axis=1), turnover_sum)
    return dict(
        adverse_gap_absorption=rat(
            (np.maximum(-g, 0) * d).sum(1), np.maximum(-g, 0).sum(1)
        ),
        late_chasers=rat(
            np.sum(np.maximum(g, 0) * np.maximum(-d, 0), axis=1),
            np.maximum(g, 0).sum(1),
        ),
        down_cash_fraction=rat((turnover * (d < 0)).sum(1), turnover_sum),
        closing_recovery=-rat((turnover * v).sum(1), turnover_sum),
        prior_selloff_volume=rat((turnover * (-d)).sum(1), turnover_sum) + d.mean(1),
        void_above=rat(np.log1p(ret[:, -6:]).sum(1), np.log1p(ret[:, w]).std(1)),
        retail_tick=1 / close[:, -1],
        range_participation=rat(spread[:, -1], cash[:, -1] / turnover.mean(1)),
        overnight_reversal=-np.mean(g * d, axis=1),
        reversal_asymmetry=rat(y, np.mean(np.abs(d), axis=1)),
        liquidity_slope=rat(turnover[:, -5:].mean(1), turnover[:, :5].mean(1)),
        gap_in_range=rat(jump[:, -1] - low_return[:, -1], spread[:, -1]),
    )


def generate(keys, until):
    result = []
    prev = []
    for year in range(keys.trade_date.min().year - 1, keys.trade_date.max().year + 1):
        paths = sorted((ROOT / "daily_raw" / f"year={year}").rglob("*.parquet"))
        data = pq.read_table(
            paths,
            partitioning=None,
            columns=KEYS
            + ["open", "high", "low", "close", "pre_close", "amount", "paused"],
            filters=[("trade_date", "<=", until.date())],
        ).to_pandas(date_as_object=False)
        data.trade_date = data.trade_date.astype("datetime64[ns]")
        prev = (prev + [data])[-2:]
        k = keys[keys.trade_date.dt.year == year]
        if not len(k):
            continue
        z = pd.concat(prev, ignore_index=True)
        days = pd.DatetimeIndex(z.trade_date.unique()).sort_values()
        ids = pd.Index(z.instrument_id.unique()).union(
            k.instrument_id.unique(), sort=False
        )
        loc = np.zeros((len(ids), len(days)), dtype=np.int32)
        loc[ids.get_indexer(z.instrument_id), days.get_indexer(z.trade_date)] = (
            np.arange(1, len(z) + 1)
        )
        check(np.count_nonzero(loc) == len(z), "duplicate")
        t = days.get_indexer(k.trade_date)
        check(t.min() >= 20, "warm-up")
        ix = loc[
            ids.get_indexer(k.instrument_id)[:, None],
            t[:, None] - np.arange(20, -1, -1),
        ]

        def array(field):
            return np.r_[np.nan, z[field].to_numpy(float)][ix]

        valid = (
            (array("paused") == 0) & (array("amount") > 0) & (array("pre_close") > 0)
        )
        fields = indicators(
            *(
                np.where(valid, array(col), np.nan)
                for col in ["open", "high", "low", "close", "pre_close", "amount"]
            )
        )
        result.append(k.assign(**fields))
    return pd.concat(result, ignore_index=True)


if __name__ == "__main__":
    import additive51 as add

    keys = base()[KEYS]
    x = generate(keys, END)
    check(keys.equals(x[KEYS]) and not np.isinf(x[list(SIGN)]).any().any(), "timing")
    path = V / "pressure.parquet"
    x.to_parquet(path, index=False)
    seal(OUT / "pressure_receipt.json", dict(fields=list(SIGN), sha256=sha(path)))
    add.develop("pressure", {"pressure": SIGN}, 28)
