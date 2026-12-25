"""Causal projection of daily, industry and next-open features onto event keys.

Only 2015–2023 event keys are used. Daily histories start in 2014. The
following-open fields are a separate information clock, never close inputs.
No labels, outcomes, executions or model scores are loaded.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DAY, ID, SECTOR = "trade_date", "instrument_id", "industry_id"
KEY = [DAY, ID]
GROUP = [DAY, SECTOR]
START, END = pd.Timestamp("2015-01-01"), pd.Timestamp("2023-12-31")
CUTOFF = (END + pd.Timedelta(days=1)).tz_localize("Asia/Shanghai")
SWITCH = pd.Timestamp("2021-12-13")
DAILY = ["chip_overhang_60d", "pre_limit_vcp_ratio"]
IND = ["ind_seal_rate_excess", "ind_has_high_board"]
OPEN = ["d1_open_gap", "ind_d1_gap_excess"]
FLOW = ["h4_large_net_to_turnover", "h4_retail_net_to_turnover", "h1_consistent_buy_ratio"]
RAW = ["open", "high", "low", "close", "pre_close", "volume", "amount", "paused", "limit_up"]
ADJ = ["adjustment_factor", "close_post"]
TICK = 0.00500001


def require(test, reason):
    if not test:
        raise ValueError(reason)


def project(path, columns, filters):
    table = pq.read_table(
        path, columns=columns, filters=filters, partitioning=None, use_threads=False
    )
    frame = table.to_pandas(date_as_object=False, ignore_metadata=True)
    if DAY in columns:
        frame[DAY] = frame[DAY].astype("datetime64[ns]")
        require(frame[DAY].le(END).all(), "Post-development records")
    return frame


def yearly(root, table, year, columns, extra=()):
    require(2014 <= year <= END.year, "Partition outside development")
    paths = sorted((root / table / f"year={year}").rglob("*.parquet"))
    require(paths, f"Missing {table} {year}")
    first = pd.Timestamp(year, 1, 1)
    last = min(pd.Timestamp(year, 12, 31), END)
    x = project(
        paths, [DAY, *columns], [(DAY, ">=", first.date()), (DAY, "<=", last.date()), *extra]
    )
    require(x[DAY].between(first, last).all(), "Invalid source dates")
    return x


def calendar(root):
    cal = pd.concat(
        [yearly(root, "trade_calendar", y, ["exchange"]) for y in range(2014, END.year + 1)]
    )
    sh, sz = (
        pd.DatetimeIndex(cal.loc[cal.exchange.eq(ex), DAY]).sort_values()
        for ex in ["XSHG", "XSHE"]
    )
    require(sh.equals(sz) and sh.is_unique, "Calendar mismatch")
    return sh


def bars(root, year):
    a = yearly(root, "daily_raw", year, [ID, *RAW])
    b = yearly(root, "daily_post_adjusted", year, [ID, *ADJ])
    require(a[KEY].equals(b[KEY]) and not a.duplicated(KEY).any(), "Daily keys mismatch")
    a[ADJ] = b[ADJ]
    return a


def memberships(root):
    path = root / "industry_membership"
    cols = [ID, SECTOR, "classification", "known_at", "effective_from"]
    where = [("known_at", "<=", END.date()), ("effective_from", "<=", END.date())]
    active = project(path, cols, where)
    closed = project(
        path, cols + ["effective_to"], where + [("effective_to", "<=", END.date())]
    )
    return active.merge(closed, on=cols, how="left", validate="1:1")


def assign_sector(keys, history):
    keys = keys[KEY].copy()
    keys["classification"] = np.where(keys[DAY].lt(SWITCH), "SW_L1:SW", "SW_L1:V2021")
    z = keys.merge(history, on=[ID, "classification"], how="left")
    active = (
        z.known_at.le(z[DAY])
        & z.effective_from.le(z[DAY])
        & (z.effective_to.isna() | z.effective_to.gt(z[DAY]))
    )
    return keys[KEY].merge(z.loc[active, KEY + [SECTOR]], on=KEY, how="left", validate="1:1")


def daily(keys, b, days):
    """Use observed exchange sessions. No carry-forward for missing observations."""
    names = pd.Index(b[ID].unique()).union(keys[ID].unique(), sort=False)
    idx = np.zeros((len(names), len(days)), dtype=np.int32)
    sessions, events = days.get_indexer(b[DAY]), days.get_indexer(keys[DAY])
    require((sessions >= 0).all() and (events >= 60).all(), "Calendar mismatch")
    idx[names.get_indexer(b[ID]), sessions] = np.arange(1, len(b) + 1)
    require(np.count_nonzero(idx) == len(b), "Duplicate daily key")
    loc = idx[names.get_indexer(keys[ID])[:, None], events[:, None] - np.arange(60, -1, -1)]
    hi, lo, close, ref, vol, amt, paused, cap, adj, post = (
        np.r_[np.nan, b[c].to_numpy(dtype=float, na_value=np.nan)][loc] for c in RAW[1:] + ADJ
    )
    active = (paused == 0) & (vol > 0) & (amt > 0)
    ok = (adj > 0) & np.isclose(close * adj, post, rtol=1e-7, atol=1e-6)
    step = (
        ok[:, :-1]
        & ok[:, 1:]
        & (ref[:, 1:] > 0)
        & np.isclose(post[:, :-1], ref[:, 1:] * adj[:, 1:], rtol=0.003, atol=0)
    )
    vwap = np.divide(amt, vol, out=np.full_like(amt, np.nan), where=active)
    in_range = (lo > 0) & (hi >= lo) & (vwap >= lo - TICK) & (vwap <= hi + TICK)
    valid = (
        ((paused == 1) | (in_range & ok))[:, :-1].all(1)
        & step.all(1)
        & active[:, -1]
        & (close[:, -1] > 0)
        & (cap[:, -1] > ref[:, -1])
    )
    weights = np.where(active[:, :-1], amt[:, :-1], 0.0)
    cost = vwap[:, :-1] * adj[:, :-1]
    level = cap[:, -1:] * adj[:, -1:]
    above = (cost > level) & ~np.isclose(cost, level, rtol=1e-12, atol=0)
    gross = weights.sum(1)
    chip = np.divide(
        (weights * above).sum(1),
        gross,
        out=np.full(len(keys), np.nan),
        where=valid & (gross > 0),
    )
    prior = np.s_[:, -21:-1]
    ret = (
        np.divide(
            close[prior],
            ref[prior],
            out=np.full_like(close[prior], np.nan),
            where=active[prior] & (ref[prior] > 0) & (close[prior] > 0) & step[prior],
        )
        - 1
    )
    short, long = ret[:, -5:].std(axis=1, ddof=1), ret.std(axis=1, ddof=1)
    ratio = np.divide(short, long, out=np.full(len(keys), np.nan), where=long > 0)
    return keys.assign(chip_overhang_60d=chip, pre_limit_vcp_ratio=ratio)


def industry(keys, b, days, history):
    """Rebuild market touches and closes directly from exchange OHLC and caps."""
    eligible = (
        b.paused.eq(False) & b.volume.gt(0) & b.limit_up.between(0, 99999, inclusive="neither")
    )
    sealed = b.close.sub(b.limit_up).abs().le(TICK)
    touched = b.high.ge(b.limit_up - TICK) | sealed
    market = b.loc[eligible & touched, KEY].copy()
    market["closed"] = sealed.loc[market.index]
    z = market.loc[market.closed, KEY].sort_values([ID, DAY]).copy()
    z["session"] = days.get_indexer(z[DAY])
    z["high_board"] = z.groupby(ID).session.diff().eq(1)
    market = market.loc[market[DAY].dt.year.eq(keys[DAY].dt.year.iloc[0])].reset_index(
        drop=True
    )
    market = market.merge(z[KEY + ["high_board"]], on=KEY, how="left", validate="1:1")
    market = market.merge(assign_sector(market, history), on=KEY, how="left", validate="1:1")
    market[IND[0]] = market.groupby(GROUP).closed.transform("mean") - market.groupby(
        DAY
    ).closed.transform("mean")
    closed = market.loc[market.closed].copy()
    closed["high_board"] = closed.high_board.astype(bool)
    unknown_high = (
        (closed[SECTOR].isna() & closed.high_board).groupby(closed[DAY]).transform("any")
    )
    others = closed.groupby(GROUP).high_board.transform("sum") - closed.high_board.astype(int)
    closed[IND[1]] = (
        others.gt(0)
        .astype(float)
        .where(closed[SECTOR].notna() & (~unknown_high | others.gt(0)))
    )
    return keys.merge(closed[KEY + [SECTOR] + IND], on=KEY, how="left", validate="1:1")


def opening(keys, quotes, days):
    """Opening observations only. A halted name never borrows the next valid quote."""
    successor = pd.Series(days, index=days).shift(-1)
    x = keys[KEY + [SECTOR]].copy()
    x["next_date"] = x[DAY].map(successor)
    x = x.merge(
        quotes.rename(columns={DAY: "next_date"}),
        on=["next_date", ID],
        how="left",
        validate="m:1",
    )
    valid = (
        x.next_date.le(END)
        & x.paused.eq(False)
        & x.open.gt(0)
        & x.pre_close.gt(0)
        & np.isfinite(x.open)
        & np.isfinite(x.pre_close)
    )
    x[OPEN[0]] = x.open / x.pre_close.where(valid) - 1
    peers = x.groupby(GROUP)[OPEN[0]]
    incomplete = (x[SECTOR].isna() & valid).groupby(x[DAY]).transform("any")
    x[OPEN[1]] = (x[OPEN[0]] - peers.transform("mean")).where(
        peers.transform("count").ge(2) & ~incomplete
    )
    return x[KEY + OPEN]


def clock_audit(root, year, source, keys):
    cols = [
        ID,
        "available_at",
        "source_updated_at",
        "net_inflow_l",
        "retail_net_inflow",
        "turnover_value",
    ]
    flow = yearly(
        root,
        "daily_money_flow",
        year,
        cols,
        [("available_at", "<=", END.date()), ("source_updated_at", "<", CUTOFF)],
    )
    z = keys.merge(flow, on=KEY, how="left", validate="1:1")
    updated = z.source_updated_at.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    known = z.available_at.eq(z[DAY]) & updated.dt.normalize().eq(z[DAY])
    result = []
    for factor, col in zip(FLOW[:2], ["net_inflow_l", "retail_net_inflow"]):
        ok = z.turnover_value.gt(0) & z[col].notna()
        calc = z[col] / z.turnover_value.where(ok)
        result.append(
            dict(
                year=year,
                feature=factor,
                rows=len(z),
                valid_u1=int(source[factor].count()),
                formula_matches=int(np.isclose(calc, source[factor]).sum()),
                verified_update_by_cutoff=int(ok.sum()),
                updated_on_T=int((ok & known).sum()),
                updated_by_1500=int(
                    (ok & known & updated.le(z[DAY] + pd.Timedelta(hours=15))).sum()
                ),
            )
        )
    return result


def pcv_audit(micro, source):
    paths = sorted(
        micro.glob("hermes-first-board-microstructure-*/daily_microstructure/*.parquet")
    )
    require(paths, "No microstructure clock metadata")
    data = project(
        paths,
        KEY + [FLOW[2], "source_updated_at"],
        [(DAY, ">=", START), (DAY, "<=", END), ("source_updated_at", "<", str(CUTOFF.date()))],
    )
    z = source[KEY + [FLOW[2]]].merge(
        data, on=KEY, how="left", validate="1:1", suffixes=("", "_raw")
    )
    updated = pd.to_datetime(z.source_updated_at)
    known = updated.dt.normalize().eq(z[DAY])
    raw = z[FLOW[2] + "_raw"]
    z["updated_on_T"] = known & raw.notna()
    z["updated_by_1500"] = z.updated_on_T & updated.le(z[DAY] + pd.Timedelta(hours=15))
    z["verified_update_by_cutoff"] = raw.notna()
    z["formula_matches"] = np.isclose(raw, z[FLOW[2]])
    res = []
    for year, g in z.groupby(z[DAY].dt.year):
        res.append(
            dict(
                year=int(year),
                feature=FLOW[2],
                rows=len(g),
                valid_u1=int(g[FLOW[2]].count()),
                **{
                    c: int(g[c].sum())
                    for c in [
                        "formula_matches",
                        "verified_update_by_cutoff",
                        "updated_on_T",
                        "updated_by_1500",
                    ]
                },
            )
        )
    return res


def compare_source(pool, data):
    rows = []
    for col in IND:
        left, right = pool[col], data[col]
        for year, group in pool.groupby(pool[DAY].dt.year):
            a, b = left.loc[group.index], right.loc[group.index]
            both = a.notna() & b.notna()
            rows.append(
                dict(
                    year=int(year),
                    feature=col,
                    rows=len(a),
                    old_valid=int(a.count()),
                    new_valid=int(b.count()),
                    common=int(both.sum()),
                    differing=int((both & ~np.isclose(a, b, rtol=1e-8, atol=1e-10)).sum()),
                    changed_missing=int((a.isna() != b.isna()).sum()),
                    mean_absolute_change=float((a - b).abs().mean()),
                )
            )
    return pd.DataFrame(rows)


def main(pool_path, snapshot, micro, out):
    out.mkdir(parents=True, exist_ok=True)
    data = project(pool_path, KEY + IND + FLOW, [(DAY, ">=", START), (DAY, "<=", END)])
    pool = data.sort_values(KEY, ignore_index=True)
    require(
        not pool.duplicated(KEY).any() and pool[DAY].between(START, END).all(),
        "Invalid event keys",
    )
    days = calendar(snapshot)
    history = memberships(snapshot)
    annual = []
    audit = []
    carry = None
    for year in range(2014, END.year + 1):
        cur = bars(snapshot, year)
        if carry is not None:
            b = pd.concat([carry, cur], ignore_index=True)
            source = pool.loc[pool[DAY].dt.year.eq(year)].reset_index(drop=True)
            keys = source[KEY]
            prices = daily(keys, b, days)
            sector = industry(keys, b, days, history)
            quotes = cur[KEY + ["open", "pre_close", "paused"]]
            if year < END.year:
                first = days[days.year == year + 1][0]
                next_open = yearly(
                    snapshot,
                    "daily_raw",
                    year + 1,
                    [ID, "open", "pre_close", "paused"],
                    [(DAY, "==", first.date())],
                )
                quotes = pd.concat([quotes, next_open], ignore_index=True)
            gaps = opening(sector, quotes, days)
            result = prices.merge(sector, on=KEY, validate="1:1").merge(
                gaps, on=KEY, validate="1:1"
            )
            annual.append(result)
            audit += clock_audit(snapshot, year, source, keys)
            print(year, len(keys), result[DAILY + IND + OPEN].count().tolist(), flush=True)
            del b
        carry = cur.loc[cur[DAY].isin(days[days.year == year][-60:])].copy()
    result = pd.concat(annual, ignore_index=True)
    audit += pcv_audit(micro, pool)
    require(pool[KEY].equals(result[KEY]), "Unexpected key drift")
    features = DAILY + IND + OPEN
    require(not np.isinf(result[features].to_numpy()).any(), "Nonfinite feature")
    require(
        result.loc[result[DAY].eq(days[-1]), OPEN].isna().all().all(), "Unseen opening leak"
    )
    require(result[DAY].max() <= END, "Beyond development")
    export = result[KEY + features].rename(columns={DAY: "date"})
    path = out / "features.parquet"
    export.to_parquet(path, index=False)
    pd.DataFrame(audit).sort_values(["year", "feature"]).to_csv(
        out / "funding_availability.csv", index=False
    )
    compare_source(pool, result).to_csv(out / "industry_rebuild.csv", index=False)
    stats = []
    for y, g in result.groupby(result[DAY].dt.year):
        for c in features:
            stats.append(
                dict(
                    year=int(y),
                    feature=c,
                    rows=len(g),
                    observed=int(g[c].count()),
                    coverage=float(g[c].notna().mean()),
                )
            )
    pd.DataFrame(stats).to_csv(out / "coverage.csv", index=False)
    meta = {
        "rows": len(result),
        "first": str(result[DAY].min().date()),
        "last": str(result[DAY].max().date()),
        "instruments": int(result[ID].nunique()),
        "sessions": int(result[DAY].nunique()),
        "close_fields": DAILY + IND,
        "next_open_fields": OPEN,
        "excluded_unverified": FLOW,
        "source_coverage": "Event keys from 2015 through 2023, historical bars from 2014. No outcome filters.",
        "prices": "Observed prices on exchange dates. Retrospective market snapshots, no tick-level vendor release proof.",
        "industry": "SW_L1:SW before 2021-12-13 and SW_L1:V2021 thereafter. Effective and known by the signal date.",
        "funding": "The cached vendor fields do not have continuous contemporaneous release evidence.",
        "open": "First succeeding exchange date only. Observation after opening, no guarantee of execution at that price.",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (out / "features_audit.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for opt in ["pool", "snapshot", "micro", "out"]:
        parser.add_argument("--" + opt, type=Path, required=True)
    args = parser.parse_args()
    main(args.pool, args.snapshot, args.micro, args.out)
