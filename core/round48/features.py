"""Six same-day signals. Source selection uses only in-scope exchange sessions."""

from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from core.round44 import features as old
from core.round41.auction import MINUTES
from .contract import END, KEYS, check

SIGNS = dict(
    reseal_max_dd=-1,
    open_duration_ratio=-1,
    reseal_vol_eff=-1,
    ignite_speed=-1,
    pre_seal_vol_surge=1,
    seal_vol_decay=-1,
)


def ratio(a, b):
    return np.divide(a, b, out=np.full(len(a), np.nan), where=b > 0)


def compute(high, low, close, amount, volume, cap, prev):
    """First seal is a minute close at the cap. A touch only requires a high."""
    shape = (len(cap), 240)
    check(
        all(
            z.shape == shape and np.isfinite(z).all()
            for z in (high, low, close, amount, volume)
        ),
        "minute grid",
    )
    check((amount >= 0).all() and (volume >= 0).all(), "negative flow")
    idx = np.arange(240)[None, :]
    limit = cap[:, None] - 0.005001
    touched = high >= limit
    sealed = close >= limit
    touch = touched.argmax(1)
    seal = sealed.argmax(1)
    elapsed = idx - seal[:, None]
    after = elapsed > 0
    pre = elapsed < 0
    opened = after & ~sealed
    # A minute can dip and re-close at the cap. Count the dip in depth only.
    depth = np.where(after & (low > 0), np.maximum(0, 1 - low / cap[:, None]), 0).max(axis=1)
    jump = high >= 1.03 * prev[:, None] - 1e-10
    valid = jump.any(1) & (jump.argmax(1) <= touch) & (prev > 0)
    before = idx < touch[:, None]
    surge = ratio(
        np.where(before & (idx >= touch[:, None] - 10), amount, 0).sum(1),
        np.where(before, amount, 0).sum(1) * 10 / np.maximum(1, touch),
    )
    early = sealed & after & (elapsed <= 30)
    late = sealed & (idx >= 210)
    out = pd.DataFrame(
        dict(
            reseal_max_dd=np.where((seal < 239) & sealed.any(1), depth, np.nan),
            open_duration_ratio=ratio(opened.sum(1), 239 - seal),
            reseal_vol_eff=ratio(
                np.where(opened, amount, 0).sum(1), np.where(pre, amount, 0).sum(1)
            ),
            ignite_speed=np.where(valid, touch - jump.argmax(1), np.nan),
            pre_seal_vol_surge=np.where(touch >= 10, surge, np.nan),
            seal_vol_decay=ratio(
                np.where(late, volume, 0).sum(1), np.where(early, volume, 0).sum(1)
            ),
        )
    )
    out.loc[
        ~sealed.any(1),
        ["reseal_max_dd", "open_duration_ratio", "reseal_vol_eff", "seal_vol_decay"],
    ] = np.nan
    out.loc[~touched.any(1), ["ignite_speed", "pre_seal_vol_surge"]] = np.nan
    out.loc[(cap <= 0) | ~np.isfinite(cap) | (close <= 0).any(1) | (low <= 0).any(1), :] = (
        np.nan
    )
    return out


def month(group):
    key = old.KEY
    left, right = group[old.DAY].min(), group[old.DAY].max()
    check(right <= END and left.to_period("M") == right.to_period("M"), "partition")
    paths = []
    for day in sorted(group[old.DAY].unique()):
        picks = list(
            old.MINUTES.glob(
                f"amazingdata-cn-a-close-limit-min1-*/minute_bars/trade_date={pd.Timestamp(day).date()}/part.parquet"
            )
        )
        check(len(picks) <= 1, "ambiguous minute file")
        paths.extend(picks)
    if not paths:
        return group[key].assign(**{k: np.nan for k in SIGNS})
    cut = right.tz_localize("Asia/Shanghai").tz_convert("UTC") + pd.Timedelta(hours=15)
    cols = ["high", "low", "close", "amount", "volume"]
    bars = old.dated(
        old.read(
            paths,
            ["trade_date", "instrument_id", "bar_time", "event_available_at", *cols],
            [
                ("trade_date", ">=", left.date()),
                ("trade_date", "<=", right.date()),
                ("bar_time", "<=", cut),
                ("event_available_at", "<=", cut),
            ],
        )
    )
    base = bars[old.DAY].dt.tz_localize("Asia/Shanghai")
    slot = (bars.bar_time - base) / pd.Timedelta(minutes=1)
    known = bars.event_available_at.between(
        bars.bar_time + pd.Timedelta(minutes=1), base + pd.Timedelta(hours=15)
    )
    x = (
        bars[slot.isin(MINUTES) & known]
        .assign(slot=slot)
        .merge(group[key], on=key, validate="m:1")
    )
    x = x.sort_values([*key, "slot"], ignore_index=True)
    size = x.groupby(key, sort=False).size()
    full = size.eq(240)
    x = x[np.repeat(full.to_numpy(), size.to_numpy())]
    good = (x.slot.to_numpy().reshape(-1, 240) == MINUTES).all(1)
    keys = size[full].index[good].to_frame(index=False)
    limits = keys.merge(group, on=key, validate="1:1")
    data = [x[k].to_numpy(float).reshape(-1, 240)[good] for k in cols]
    return keys.join(
        compute(*data, limits.limit_up.to_numpy(float), limits.pre_close.to_numpy(float))
    )


def build(keys):
    check(
        keys.trade_date.max() <= END and keys.trade_date.min() >= pd.Timestamp("2015-01-01"),
        "scope",
    )
    base = keys.rename(columns={"trade_date": old.DAY})
    months = []
    for year, group in base.groupby(base[old.DAY].dt.year):
        raw = old.annual("daily_raw", [old.ID, "pre_close", "limit_up"], int(year), END)
        subset = group.merge(raw, on=old.KEY, validate="1:1")
        check(len(subset) == len(group), "missing limit")
        months.extend(g for _, g in subset.groupby(subset[old.DAY].dt.month))
    with ThreadPoolExecutor(4) as pool:
        values = pd.concat(pool.map(month, months), ignore_index=True)
    values = values.rename(columns={old.DAY: "trade_date"}).set_index(KEYS)
    check(
        values.index.is_unique and not np.isinf(values.to_numpy()).any(), "duplicate/infinite"
    )
    return values.reindex(pd.MultiIndex.from_frame(keys)).sort_index()
