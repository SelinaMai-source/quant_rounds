"""Daily snapshot and causal candidate-market joins for models and execution stress."""

from datetime import date

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from zyquant.data import DataSnapshot

from core.paths import SNAPSHOT_RELATIVE, stock_path

from .common import DATA, HEADS, KEY, OUT, PRIV, dump, fingerprint, status


def basic_panel(name):
    cols = (
        KEY
        + list(HEADS[0].features)
        + [
            "next1_date",
            "next2_date",
            "next1_open",
            "actual_exit_date",
            "label_exit_rule_net",
            "label_e2_net",
            "g0_turnover",
        ]
    )
    x = pd.read_parquet(DATA / (name + ".parquet"), columns=cols)
    for key in ["trade_date", "next1_date", "next2_date", "actual_exit_date"]:
        x[key] = pd.to_datetime(x[key])
    x["instrument_id"] = x.instrument_id.astype(str)
    return (
        x.set_index(KEY, verify_integrity=True).sort_index().replace([np.inf, -np.inf], np.nan)
    )


def height(limits, dates):
    """A missing market session breaks a streak. Only observed limit closes can contribute."""
    limits = limits.sort_values(["instrument_id", "trade_date"])
    n = dates.get_indexer(limits.trade_date)
    assert (n >= 0).all()
    breaks = (np.diff(n, prepend=-2) != 1) | limits.instrument_id.ne(
        limits.instrument_id.shift()
    ).to_numpy()
    streak = limits.groupby(np.cumsum(breaks)).cumcount() + 1
    return streak.groupby(limits.trade_date).max().reindex(dates, fill_value=0)


def exchange_days(observed):
    calendar = ds.dataset(stock_path(SNAPSHOT_RELATIVE) / "trade_calendar", format="parquet")
    t = calendar.to_table(
        columns=["trade_date", "exchange"],
        filter=(
            (ds.field("trade_date") >= date(2013, 1, 1))
            & (ds.field("trade_date") <= date(2026, 7, 24))
        ),
    ).to_pandas()
    days = pd.DatetimeIndex(
        pd.to_datetime(t.trade_date.dropna().unique()), name="trade_date"
    ).sort_values()
    if not days.equals(observed):
        raise ValueError(
            f"Exchange calendar disagreement. Missing {len(days.difference(observed))}, extra {len(observed.difference(days))}"
        )
    return days, t.groupby("exchange").trade_date.nunique().to_dict()


def eligibility(view, market):
    known_limit = market.limit_up.between(0, 99999, inclusive="neither").fillna(False)
    paused = market.paused.eq(True).fillna(False)
    live = market.paused.eq(False).fillna(False)
    open_ok = view.open_known.eq(True).fillna(False)
    known = view.entry_aligned & (paused | (live & open_ok & known_limit))
    tradable = known & live & view.open_limit_up.eq(False)
    original = view.entry_aligned & open_ok & view.open_limit_up.eq(False)
    audit = {
        "paused": int(paused.sum()),
        "pause_unknown": int(market.paused.isna().sum()),
        "limit_unknown_or_invalid": int((~known_limit).sum()),
        "open_unknown": int((~open_ok).sum()),
        "entry_disposition_known": int(known.sum()),
        "old_mask_admitted": int(original.sum()),
        "new_mask_admitted": int(tradable.sum()),
        "newly_excluded": int((original & ~tradable).sum()),
    }
    return known, tradable, audit


def raw():
    snap = DataSnapshot(stock_path(SNAPSHOT_RELATIVE), verify_hashes=False)
    panel = basic_panel("five_candidate").reset_index()
    days = []
    lookup = []
    limit_events = []
    for year in range(2013, 2027):
        start = date(year, 1, 1)
        end = min(date(year, 12, 31), date(2026, 7, 24))
        m = snap.table(
            "daily_raw",
            start=start,
            end=end,
            cutoff=snap.metadata.as_of_date,
            fields=KEY + ["open", "close", "volume", "limit_up", "paused"],
        )
        m["trade_date"] = pd.to_datetime(m.trade_date)
        days.extend(m.trade_date.unique())
        ok = m.limit_up.between(0, 99999, inclusive="neither")
        live = m.paused.eq(False) & m.volume.gt(0)
        m["close_limit"] = ok & live & (m.close + 1e-6 >= m.limit_up - 0.005)
        m["open_limit_up"] = ok & (m.open + 1e-6 >= m.limit_up - 0.005)
        m["open_known"] = m.open.gt(0) & np.isfinite(m.open)
        limit_events.append(m.loc[m.close_limit, KEY])
        use = pd.concat(
            [
                panel[KEY],
                panel[["next1_date", "instrument_id"]].rename(
                    columns={"next1_date": "trade_date"}
                ),
            ],
            ignore_index=True,
        )
        use = use[use.trade_date.dt.year.eq(year)].drop_duplicates()
        lookup.append(use.merge(m, on=KEY, how="left", validate="1:1"))
        print("Read", year, len(m), flush=True)
    calendar, exchange_counts = exchange_days(
        pd.DatetimeIndex(sorted(set(days)), name="trade_date")
    )
    z = pd.concat(lookup).set_index(KEY, verify_integrity=True)
    view = panel[KEY].copy()
    view["entry"] = view.trade_date.map(pd.Series(calendar, index=calendar).shift(-1))
    idx = pd.MultiIndex.from_frame(view[["entry", "instrument_id"]])
    d1 = z.reindex(idx).reset_index(drop=True)
    view["open_limit_up"] = d1.open_limit_up
    view["open_known"] = d1.open_known
    view["close_limit"] = d1.close_limit
    view["gap"] = d1.open / z.close.reindex(pd.MultiIndex.from_frame(view[KEY])).to_numpy() - 1
    view["entry_aligned"] = view.entry.eq(panel.next1_date)
    # Preserve the historical open-limit flag for native scenario replay only.
    view["opening_known"], view["tradable"], mask_audit = eligibility(view, d1)
    view = view.set_index(KEY)
    view.to_parquet(PRIV / "market.parquet")
    height(pd.concat(limit_events, ignore_index=True), calendar).rename(
        "height"
    ).to_frame().to_parquet(PRIV / "height.parquet")
    provenance = {
        "snapshot_id": snap.metadata.dataset_id,
        "snapshot_fingerprint": snap.metadata.fingerprint,
        "trading_dates": len(calendar),
        "calendar": {
            "independent": "trade_calendar",
            "exchanges": exchange_counts,
            "missing": 0,
            "extra": 0,
        },
        "opening_exclusions_including_overlap": mask_audit,
        "market_sha256": fingerprint(PRIV / "market.parquet"),
        "height_sha256": fingerprint(PRIV / "height.parquet"),
        "source_sha256": {
            p.name: fingerprint(p)
            for p in sorted(DATA.glob("*_*.parquet"))
            if p.stem.startswith(("five", "ten"))
        },
        "pre_filter_events": len(view),
        "entry_open_limit_count": int(view.open_limit_up.sum()),
        "entry_dates_missing_or_different": int((~view.entry_aligned).sum()),
        "open_known": int(view.open_known.sum()),
    }
    dump(OUT / "provenance.json", provenance)


def main():
    raw()
    status("CHECK_CALENDAR")
