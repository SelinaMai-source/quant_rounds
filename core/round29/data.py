"""Continuous stock sessions and independently eligible market aggregates."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.round27.features import RAW_COLUMNS
from core.round27.io import write_json, write_parquet
from core.round28.contract import digest
from core.round28.data import _range, calendar, circulating_shares, dated, load_candidate_inputs, reference_tables, sources, table
from core.round28.factors import KEYS, TICK_TOL, normal_band
from core.stock_readonly import sha256_file

from .contract import CONFIG, FEATURES
from .factors import pre_event


def inventory(project, out):
    old_root = project / "result/round28"
    run = json.loads((old_root / "audit/run_record.json").read_text())
    source = pd.read_csv(old_root / "audit/source_files.csv")
    pertinent = source["path"].str.contains(
        r"/(?:daily_raw|daily_post_adjusted|trade_calendar|special_treatment|instruments|corporate_actions|share_capital|equ_shares_change)/|candidate_panel\.parquet"
    )
    files = source.loc[pertinent].copy()
    archives = sources(project)
    halts = [Path("/data1/Stock/data/acquisitions/hermes-cn-a-2010-20260724-v7-rebuild/raw/md_sec_halt/part-all.parquet"),
             archives[1].path.parent / "raw/md_sec_halt/part-all.parquet"]
    for path in halts:
        files.loc[len(files) + len(source), ["source", "path", "file", "bytes", "sha256"]] = [
            "Hermes raw full-session halt intervals", str(path), path.name, path.stat().st_size, sha256_file(path)]
    for row in files.itertuples(index=False):
        if sha256_file(Path(row.path)) != row.sha256:
            raise RuntimeError(f"stock data source changed since Run28: {row.file}")
    days = calendar(*archives[:2])
    file_version = digest(files[["path", "sha256"]].sort_values("path").to_dict("records"))
    payload = {"status": "COMPLETE", "utc": datetime.now(timezone.utc).isoformat(), "new_remote_downloads": 0,
               "round28_data_version": run["data_version"], "input_version": file_version,
               "first_session": str(days[0].date()), "end_session": str(days[-1].date()),
               "expected_sessions": len(days), "source_files": len(files),
               "requested_fields": {"Hermes daily_raw": "OHLC CNY, pre_close same-session reference, volume shares, pause and exchange limits",
                                    "Hermes daily_post_adjusted": "post-adjustment multiplier and close, verified against raw prices",
                                    "Hermes original capital event": "FLOAT_SHARES; announcement date known after day + effective date",
                                    "Hermes instruments/ST/md_sec_halt": "effective listing, delisting, risk warning, and documented halt intervals"},
               "vintage": "verified archived files; vendor full historical revision timing inherits Round28 limits"}
    files.to_csv(out / "audit/source_files.csv", index=False)
    write_json(out / "audit/data_manifest.json", payload)
    return payload


def known_halts(new, old, sessions):
    roots = [Path("/data1/Stock/data/acquisitions/hermes-cn-a-2010-20260724-v7-rebuild/raw"),
             new.path.parent / "raw"]
    symbols = []
    pauses = []
    for root in roots:
        raw = pd.read_parquet(root / "md_security/part-all.parquet", columns=["SECURITY_ID", "TICKER_SYMBOL", "EXCHANGE_CD"])
        raw["instrument_id"] = raw["TICKER_SYMBOL"].astype(str).str.zfill(6) + "." + raw["EXCHANGE_CD"]
        symbols.append(raw[["SECURITY_ID", "instrument_id"]])
        pauses.append(pd.read_parquet(root / "md_sec_halt/part-all.parquet",
                                      columns=["SECURITY_ID", "HALT_BEGIN_TIME", "RESUMP_BEGIN_TIME"]))
    identifiers = pd.concat(symbols, ignore_index=True).drop_duplicates("SECURITY_ID").set_index("SECURITY_ID")["instrument_id"]
    hist = pd.concat(pauses, ignore_index=True).drop_duplicates()
    hist["instrument_id"] = hist["SECURITY_ID"].map(identifiers)
    hist = dated(hist, "HALT_BEGIN_TIME", "RESUMP_BEGIN_TIME")
    hist = hist.dropna(subset=["instrument_id", "HALT_BEGIN_TIME"])
    cutoff = sessions[-1] + pd.Timedelta(days=1)
    hist["begin"] = hist["HALT_BEGIN_TIME"].dt.normalize()
    # An old archive with a null resumption must not override a resumed
    # current vintage. Daily observed actual trading always takes precedence.
    hist["end"] = hist["RESUMP_BEGIN_TIME"].dt.normalize() + pd.to_timedelta(
        hist["RESUMP_BEGIN_TIME"].dt.hour.ge(15).astype(int), unit="D")
    hist = hist.sort_values("end", na_position="last").drop_duplicates(["instrument_id", "begin"])
    hist["end"] = hist["end"].fillna(cutoff)
    hist.loc[hist["HALT_BEGIN_TIME"].dt.hour.ge(10), "begin"] += pd.Timedelta(days=1)
    return {k: list(zip(x["begin"], x["end"])) for k, x in hist.groupby("instrument_id")}


def st_timeline(old, new):
    history = pd.concat([table(old, "special_treatment"), table(new, "special_treatment")], ignore_index=True)
    history = dated(history.drop_duplicates("source_record_id", keep="first"), "effective_from", "known_at")
    history = history.dropna(subset=["effective_from", "known_at"]).sort_values(["effective_from", "known_at"], kind="stable")
    history["asof"] = history[["effective_from", "known_at"]].max(axis=1)
    history["is_st"] = history["name"].fillna("").astype(str).str.contains("ST", regex=False)
    return {name: list(zip(block["asof"], block["is_st"])) for name, block in history.groupby("instrument_id")}


def materialize(project, root, *, candidate_keys=None):
    old, new, prepared = sources(project)
    days = calendar(old, new)
    expected_dates = days.to_numpy()
    old_candidate = load_candidate_inputs(prepared)
    panel = pd.concat([f[KEYS] for pieces in old_candidate.values() for f in pieces], ignore_index=True).drop_duplicates()
    panel = panel.loc[panel["trade_date"].ge("2015-01-01")].sort_values(KEYS)
    if candidate_keys is not None:
        panel = candidate_keys[KEYS].drop_duplicates().sort_values(KEYS)
    events = {name: days.get_indexer(block["trade_date"]) for name, block in panel.groupby("instrument_id", sort=False)}
    raw = _range(old, new, "daily_raw", RAW_COLUMNS)
    adjusted = _range(old, new, "daily_post_adjusted", KEYS + ["adjustment_factor", "close_post"])
    raw = raw.merge(adjusted, on=KEYS, how="left", validate="one_to_one")
    del adjusted
    listing = pd.concat([table(new, "instruments"), table(old, "instruments")], ignore_index=True)
    listing = dated(listing, "list_date", "delist_date")
    # Retain the oldest known listing and an actual delisting from either vintage.
    listed = listing.groupby("instrument_id")["list_date"].min()
    delisted = listing.groupby("instrument_id")["delist_date"].min()
    cap, _, actions, _, ref = reference_tables(old, new)
    st_events = st_timeline(old, new)
    halted = known_halts(new, old, days)
    aggregates = np.zeros((6, len(days)))
    candidate_arrays = {}
    counts = Counter()
    for instrument, block in raw.groupby("instrument_id", sort=False):
        code = str(instrument)
        shsz = code.endswith(".XSHG") and code.startswith(("60", "68")) or code.endswith(".XSHE") and code.startswith(("00", "30"))
        if code not in events and not shsz:
            continue
        local_dates = days.get_indexer(block["trade_date"])
        valid_day = local_dates >= 0
        locs = local_dates[valid_day]
        def dense(name):
            arr = np.full(len(days), np.nan)
            arr[locs] = block[name].to_numpy(dtype=float, na_value=np.nan)[valid_day]
            return arr
        op, high, low, close, pre, v, paid, paused, up, down, adj, post = (
            dense(k) for k in ["open", "high", "low", "close", "pre_close", "volume", "amount", "paused", "limit_up",
                              "limit_down", "adjustment_factor", "close_post"])
        traded = (paused == 0) & (v > 0) & (op > 0) & (close > 0)
        previous = np.r_[np.nan, close[:-1]]
        previous_adj = np.r_[np.nan, adj[:-1]]
        with np.errstate(divide="ignore", invalid="ignore"):
            ex_ratio = previous / pre
            adj_ratio = adj / previous_adj
            r_adjusted = close * adj / (previous * previous_adj) - 1
            vwap = paid / v
        valid_adj = ((adj > 0) & (previous_adj > 0) & (pre > 0) &
                     np.isclose(close * adj, post, rtol=1e-8, atol=1e-6) &
                     np.isclose(ex_ratio, adj_ratio, rtol=.003, atol=0))
        r = np.where(traded & valid_adj, r_adjusted, np.nan)
        st = np.zeros(len(days), dtype=bool)
        for day, flagged in st_events.get(code, []):
            st[days.searchsorted(day):] = flagged
        band = normal_band(code, days, pre, up, down, st)
        float_cap = None
        if code in events:
            shares = circulating_shares(days, cap.get(code))
            with np.errstate(divide="ignore", invalid="ignore"):
                valid_volume = traded & (shares > 0) & (vwap >= low - TICK_TOL) & (vwap <= high + TICK_TOL)
                q = np.where(valid_volume & np.isfinite(v / shares), v / shares, np.nan)
            float_cap = np.where(traded & (shares > 0), shares * close, np.nan)
        accepted, touch = np.zeros(len(days), dtype=bool), np.zeros(len(days), dtype=bool)
        if shsz and pd.notna(listed.get(code)):
            at = days.searchsorted(listed[code])
            if listed[code] < days[0]:
                # Stocks listed before our buffer are already >60 days old at all used response dates.
                at = -60
            stop = days.searchsorted(delisted.get(code), side="left") if pd.notna(delisted.get(code)) else len(days)
            age = (np.arange(len(days)) >= at + 59) & (np.arange(len(days)) < stop)
            confirmed_pause = paused == 1
            for begin, end in halted.get(code, []):
                ix = (days >= begin) & (days < end)
                confirmed_pause |= ix & ~traded
            exceptional_band = traded & (up > 0) & (down > 0) & ~np.isfinite(band)
            expected = age & ~st & ~confirmed_pause & ~exceptional_band
            price_ready = np.isfinite(high) & np.isfinite(low) & (low > 0) & (high >= low)
            accepted = expected & np.isfinite(r) & np.isfinite(band) & price_ready
            touch = accepted & ((high >= up - TICK_TOL) | (low <= down + TICK_TOL))
            aggregates[0] += expected
            aggregates[1] += accepted
            aggregates[2] += np.where(accepted, r, 0)
            aggregates[3] += touch
            aggregates[4] += age & confirmed_pause
            aggregates[5] += age & st
            if pd.notna(delisted.get(code)):
                counts["historically_delisted_securities_encountered"] += 1
        if code in events:
            candidate_arrays[code] = (r, q, np.where(np.isfinite(band), q, np.nan), float_cap, accepted, touch)
    n, valid, total_r, touches, suspended, st_count = aggregates
    with np.errstate(divide="ignore", invalid="ignore"):
        coverage = valid / n
        market = np.where(coverage >= .95, total_r / valid, np.nan)
        attention = np.where(coverage >= .95, touches / valid, np.nan)
    daily = pd.DataFrame({"trade_date": days, "expected": n.astype(int), "valid": valid.astype(int), "coverage": coverage,
                          "ret_equal_weight": market, "touch_rate": attention, "touch_count": touches.astype(int),
                          "suspended_excluded": suspended.astype(int), "st_excluded": st_count.astype(int)})
    daily.to_csv(root / "audit/market_coverage_daily.csv", index=False)
    rows = []
    for code, positions in events.items():
        if code not in candidate_arrays:
            continue
        r, q, normal_q, float_cap, in_market, touched = candidate_arrays[code]
        others = valid - in_market
        with np.errstate(divide="ignore", invalid="ignore"):
            m = np.where((coverage >= .95) & (others > 0),
                         (total_r - np.where(in_market, r, 0)) / others, np.nan)
            attention = np.where((coverage >= .95) & (others > 0), (touches - touched) / others, np.nan)
        values = pre_event(r, q, normal_q, m, attention, float_cap, positions)
        rows.extend(dict(record, trade_date=expected_dates[pos], instrument_id=code)
                    for pos, record in zip(positions, values, strict=True))
    out = panel.merge(pd.DataFrame(rows), on=KEYS, how="left", validate="one_to_one")
    for fid in FEATURES:
        key = f"{fid}_status"
        out[key] = out[key].fillna("NO_INSTRUMENT_HISTORY")
    output = root / "factors/factor_panel.parquet"
    write_parquet(output, out)
    counts.update(ref)
    note = {**counts, "status": "COMPLETE", "candidate_rows": len(out), "market_days_below_95pct": int((coverage < .95).sum()),
            "full_market_daily_sessions": len(daily), "factor_panel_sha256": sha256_file(output),
            "planning_definition": "PIT listed/delisted stocks, ST transition log, signed halt notices, daily observed quote; ambiguous fields remain in potential coverage.",
            "normal_limit_exception": "Only evidenced nonstandard finite positive bands are excluded as exceptional; missing fields damage coverage.",
            "factors": {fid: {"coverage": float(out[col].notna().mean()), "reasons": out[f"{fid}_status"].value_counts().to_dict()}
                        for fid, col in FEATURES.items()}}
    write_json(root / "audit/factor_construction.json", note)
    return note
