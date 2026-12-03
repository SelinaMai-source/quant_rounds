"""Build the two daily factors with an exchange-session clock."""

from datetime import date

import numpy as np
import pandas as pd

from core.round27.features import RAW_COLUMNS
from core.round27.io import write_json, write_parquet
from core.round28.data import _range, calendar, dated, sources, table
from core.round28.factors import TICK_TOL, KEYS
from core.round29.data import st_timeline
from core.stock_readonly import sha256_file

ISSUED_V2021 = pd.Timestamp("2021-12-13")


def pair_spread(close, high, low, valid, adj_step):
    """At index t use t+1 only; the caller ends the lookback at D-2."""
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.log(close)
        eta = (np.log(high) + np.log(low)) / 2
        v = (c[:-1] - eta[:-1]) * (c[:-1] - eta[1:])
    output = np.full(len(close), np.nan)
    good = valid[:-1] & valid[1:] & adj_step[1:]
    output[:-1] = np.where(good, 2 * np.sqrt(np.maximum(v, 0.0)), np.nan)
    return output


def spread_at(series, idx):
    pairs = series[max(0, idx-20):max(0, idx-1)]
    finite = pairs[np.isfinite(pairs)]
    return (float(finite.mean()) if idx >= 20 and len(finite) >= 12 else np.nan, len(finite), int((finite == 0).sum()))


def spread(raw, old, recent, days, keys):
    instruments = set(keys["instrument_id"])
    adj = _range(old, recent, "daily_post_adjusted", KEYS+["adjustment_factor", "close_post"], start=date(2014, 10, 1))
    adj = adj.loc[adj["instrument_id"].isin(instruments)]
    one = raw.loc[raw["instrument_id"].isin(instruments)].merge(adj, on=KEYS, validate="one_to_one", how="left")
    wanted = {str(x): days.get_indexer(group["trade_date"]) for x, group in keys.groupby("instrument_id", sort=False)}
    records = []
    for name, block in one.groupby("instrument_id", sort=False):
        a = block.set_index("trade_date").reindex(days)
        c, h, lo, p, v, paused, up, down, mult, post = (
            a[k].to_numpy(dtype=float, na_value=np.nan) for k in ("close", "high", "low", "pre_close", "volume",
                                                                   "paused","limit_up","limit_down","adjustment_factor","close_post"))
        with np.errstate(divide="ignore", invalid="ignore"):
            previous_close = np.r_[np.nan, c[:-1]]
            previous_factor = np.r_[np.nan, mult[:-1]]
            ex = previous_close / p
            ratio = mult / previous_factor
        valid_adjacent = (p > 0) & (mult > 0) & (previous_factor > 0) & np.isclose(ex, ratio, rtol=.003, atol=0)
        bands = np.isfinite(up) & np.isfinite(down) & (down > 0) & (up >= down)
        not_touch = bands & (h < up - TICK_TOL) & (lo > down + TICK_TOL)
        visible = ((paused == 0) & (v > 0) & (lo > 0) & (h > lo) & (lo <= c) & (c <= h)
                   & (mult > 0) & np.isclose(c*mult, post, rtol=1e-8, atol=1e-6) & not_touch)
        pairs = pair_spread(c*mult, h*mult, lo*mult, visible, valid_adjacent)
        for i in wanted.get(str(name), []):
            factor, available, zeros = spread_at(pairs, i)
            records.append({"trade_date": days[i], "instrument_id": name, "r30_chl20": factor,
                            "n1_valid_pairs": available, "n1_legitimate_zero_pairs": zeros,
                            "n1_status": "OK" if np.isfinite(factor) else "FEWER_THAN_12_VALID_PAIRS"})
    return pd.DataFrame(records)


def memberships(old, recent):
    data = pd.concat([table(old, "industry_membership"), table(recent, "industry_membership")], ignore_index=True)
    data = dated(data.drop_duplicates("source_record_id", keep="first").copy(), "effective_from", "effective_to", "known_at")
    data = data.dropna(subset=["known_at", "effective_from", "industry_id"])
    data["first"] = data[["known_at", "effective_from"]].max(axis=1)
    return {key: group.sort_values(["effective_from", "known_at"], kind="stable")
            for key, group in data.groupby("instrument_id")}


def pit_industry(timeline, days):
    output = np.full(len(days), None, dtype=object)
    if timeline is None:
        return output
    for event in timeline.itertuples(index=False):
        if event.classification == "SW_L1:SW":
            left = event.first
            right = min(event.effective_to, ISSUED_V2021) if pd.notna(event.effective_to) else ISSUED_V2021
        elif event.classification == "SW_L1:V2021":
            left = max(event.first, ISSUED_V2021)
            right = event.effective_to if pd.notna(event.effective_to) else days[-1] + pd.Timedelta(days=1)
        else:
            continue
        if left < right:
            output[days.searchsorted(left):days.searchsorted(right)] = event.industry_id
    return output


def leader_returns(eligible, targets):
    """Freeze one size-sorted cohort per lagged day/industry; never refill."""
    active = eligible.dropna(subset=["industry_id", "market_cap"]).copy()
    active = active.loc[active["market_cap"].gt(0)]
    active = active.sort_values(["trade_date", "industry_id", "market_cap", "instrument_id"],
                                ascending=[True, True, False, True], kind="stable")
    g = active.groupby(["trade_date", "industry_id"], sort=False)
    active["league_rank"] = g.cumcount() + 1
    active["leader_slots"] = np.ceil(.30 * g["instrument_id"].transform("size")).astype(int)
    selected = active.loc[active["league_rank"].le(active["leader_slots"])].copy()
    selected["oc_valid"] = selected["D_oc"].where(selected["D_unlimited_valid"].eq(True))
    totals = selected.groupby(["trade_date","industry_id"]).agg(
        available_count=("oc_valid","count"), industry_sum=("oc_valid","sum"), leader_slots=("leader_slots","first")).reset_index()
    factor = targets.merge(totals, on=["trade_date","industry_id"], how="left", validate="many_to_one")
    mine = selected[KEYS+["oc_valid"]].rename(columns={"oc_valid":"own_in_leader"})
    factor = factor.merge(mine, on=KEYS, how="left", validate="one_to_one")
    valid = factor["available_count"] - factor["own_in_leader"].notna().astype(int)
    values = factor["industry_sum"] - factor["own_in_leader"].fillna(0)
    factor["r30_leader_oc_d"] = (values / valid.where(valid.ge(3)))
    factor["n2_available_peers"] = valid
    factor["n2_status"] = np.select([factor["industry_id"].isna(), factor["available_count"].isna(), valid.lt(3)],
                                    ["NO_PIT_INDUSTRY","NO_LAGGED_LEADER_SET","FEWER_THAN_3_VALID_LEADERS"], default="OK")
    return factor


def construct_leaders(old, new, raw, days, keys):
    reg = pd.concat([table(old, "instruments"), table(new, "instruments")], ignore_index=True)
    reg = dated(reg, "list_date", "delist_date")
    list_date = reg.groupby("instrument_id")["list_date"].min().to_dict()
    delist_date = reg.groupby("instrument_id")["delist_date"].min().to_dict()
    industry = memberships(old, new)
    st = st_timeline(old, new)
    index = pd.Series(np.arange(len(days)), index=days)
    quoted = raw[KEYS+["open","close","high","low","volume","paused","limit_up","limit_down","pre_close"]].copy()
    quoted["session"] = quoted["trade_date"].map(index).astype(int)
    valid = quoted["paused"].eq(False) & quoted["volume"].gt(0) & quoted["open"].gt(0) & quoted["close"].gt(0)
    bounds = quoted["limit_up"].gt(0) & quoted["limit_down"].gt(0) & quoted["high"].ge(quoted["low"]) & quoted["low"].gt(0)
    touch = quoted["high"].ge(quoted["limit_up"]-TICK_TOL) | quoted["low"].le(quoted["limit_down"]+TICK_TOL)
    quoted["D_oc"] = np.log(quoted["close"].where(valid) / quoted["open"].where(valid))
    quoted["D_unlimited_valid"] = valid & bounds & ~touch
    future_quotes = quoted[["session","instrument_id","D_oc","D_unlimited_valid"]].copy()
    future_quotes["session"] -= 1
    del quoted
    valuations = _range(old, new, "daily_valuation", KEYS+["market_cap","available_at"], start=date(2014, 10, 1))
    asof = pd.to_datetime(valuations["available_at"])
    valuations = valuations.loc[asof.notna() & asof.le(valuations["trade_date"]) & valuations["market_cap"].gt(0),
                                  KEYS + ["market_cap"]].copy()
    valuations["session"] = valuations["trade_date"].map(index).astype(int)
    valuations = valuations.loc[valuations["session"].lt(len(days)-1)]
    # The candidate has only an industry lookup at D-1. It need not itself
    # qualify among those used for the reference portfolios.
    target = keys.copy()
    index_values = days.get_indexer(target["trade_date"]) - 1
    target["session"] = index_values
    target["industry_id"] = None
    eligibles = []
    for instrument, grp in valuations.groupby("instrument_id", sort=False):
        code = str(instrument)
        normal = code.endswith(".XSHG") and code.startswith(("60", "68")) or code.endswith(".XSHE") and code.startswith(("00", "30"))
        listing = list_date.get(code)
        if not normal or pd.isna(listing):
            continue
        pivot = days.searchsorted(listing) if listing >= days[0] else -60
        last = delist_date.get(code)
        delist_at = days.searchsorted(last) if pd.notna(last) else len(days)
        status = np.zeros(len(days), dtype=bool)
        for when, flagged in st.get(code, []):
            status[days.searchsorted(when):] = flagged
        session = grp["session"].to_numpy()
        mask = (session >= pivot+59) & (session < delist_at) & ~status[session]
        if mask.any():
            s = grp.loc[mask].copy()
            s["industry_id"] = pit_industry(industry.get(code), days)[s["session"].to_numpy()]
            eligibles.append(s)
    for code, rows in target.groupby("instrument_id").groups.items():
        dates = target.loc[rows, "session"]
        target.loc[rows, "industry_id"] = pit_industry(industry.get(code), days)[dates.to_numpy()]
    participants = pd.concat(eligibles, ignore_index=True)
    participants = participants.merge(future_quotes, on=["session","instrument_id"], how="left", validate="one_to_one")
    market = participants.groupby("session")["D_oc"].mean()
    target["r30_market_oc_d"] = target["session"].map(market)
    participants["trade_date"] = days[participants["session"]+1]
    result = leader_returns(participants, target)
    return result[KEYS+["r30_leader_oc_d","n2_available_peers","n2_status","r30_market_oc_d"]], {
        "lagged_member_cap_records": len(participants), "industry_finite_market_records": int(participants["industry_id"].notna().sum()),
        "pit_source": "SW L1 legacy before 2021-12-13, V2021 thereafter; effective range and recorded known_at, plus D-1 available valuation",
        "official_taxonomy_start": str(ISSUED_V2021.date()), "market_intraday_control": "equal-weight log C/O among D-1 eligible size-available Shanghai/Shenzhen A-shares with D-day valid trades",
        "vendor_vintage": "Original known_at and available_at observed; snapshot does not prove unrevised historical reproduction",
    }


def materialize(project, root, keys):
    old, recent, _ = sources(project)
    days = calendar(old, recent)
    raw = _range(old, recent, "daily_raw", RAW_COLUMNS, start=date(2014, 10, 1))
    s = spread(raw, old, recent, days, keys)
    # Last daily valuation has no D+1 within the fixed observation window.
    # The final signal D itself uses November 27 data, so it is retained.
    n2, review = construct_leaders(old, recent, raw, days, keys)
    path = root/"private/daily_factors.parquet"
    combined = keys.merge(s, on=KEYS, how="left", validate="one_to_one").merge(n2, on=KEYS, how="left", validate="one_to_one")
    write_parquet(path, combined)
    write_json(root/"audit/daily_factor_inputs.json", {"status":"COMPLETE","sha256":sha256_file(path),"candidate_rows":len(combined),**review})
