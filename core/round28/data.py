"""Discover and validate the project archives and materialize Round 28 inputs."""

from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from zyquant.data import DataSnapshot

from core.paths import SNAPSHOT_RELATIVE, stock_path
from core.round27.archive_snapshot import ArchiveSnapshot
from core.round27.features import RAW_COLUMNS
from core.round27.io import write_json, write_parquet
from core.round7.contract import FIVE_FEATURES
from core.stock_readonly import sha256_file

from .contract import BEGIN, BRIDGE, CUTOFF, FEATURES, HEADS, digest
from .factors import KEYS, compute_instrument

OLD_END = date(2026, 7, 24)
END = date.fromisoformat(CUTOFF)
START = date.fromisoformat(BEGIN)
NEXT = date(2026, 7, 25)
CORE_MARKET = [c for c in RAW_COLUMNS if c != "amount"]


def dated(frame, *columns):
    for col in columns or ["trade_date"]:
        frame[col] = pd.to_datetime(frame[col], errors="coerce")
    return frame


def sources(project):
    old = DataSnapshot(stock_path(SNAPSHOT_RELATIVE), verify_hashes=False)
    archive = project / "result" / "round27" / "inputs" / "acquisitions"
    candidates = sorted(archive.glob("*/round27_normalization.json"))
    if not candidates:
        raise FileNotFoundError("Round 27 archived Hermes canonical inputs are required")
    prepared = project / "result" / "round27" / "prepared"
    import json
    info = json.loads((prepared / "manifest.json").read_text())
    canonical = archive / f"round27-{info['snapshot_fingerprint'][:12]}" / "canonical"
    if not canonical.is_dir():
        raise FileNotFoundError(canonical)
    return old, ArchiveSnapshot(canonical, info["snapshot_fingerprint"]), prepared


def table(snap, name, **kwargs):
    return snap.table(name, cutoff=snap.metadata.as_of_date, **kwargs)


def calendar(old, new):
    a = table(old, "trade_calendar", start=START, end=OLD_END)
    b = table(new, "trade_calendar", start=NEXT, end=END)
    canonical = dated(pd.concat([a, b], ignore_index=True))
    return pd.DatetimeIndex(canonical.loc[canonical["exchange"].eq("XSHG"), "trade_date"].unique()).sort_values()


def _range(old, new, name, fields, start=START):
    past = table(old, name, start=start, end=OLD_END, fields=fields)
    later = table(new, name, start=NEXT, end=END, fields=fields)
    combined = dated(pd.concat([past, later], ignore_index=True))
    if combined.duplicated(KEYS).any():
        raise ValueError(f"{name} contains duplicate stock/session keys")
    return combined


def share_sources(old, new):
    archived = Path("/data1/Stock/data/acquisitions/hermes-cn-a-2010-20260724-v7-rebuild") / "raw"
    return [archived / "equ_shares_change/part-all.parquet",
            new.path.parent / "raw/equ_shares_change/part-all.parquet"]


def reference_tables(old, new):
    listing = pd.concat([table(old, "instruments"), table(new, "instruments")], ignore_index=True)
    listing = dated(listing.drop_duplicates("instrument_id", keep="first").copy(), "list_date")
    stable_tickers = listing.loc[~listing["symbol"].duplicated(keep=False)].set_index("symbol")["instrument_id"]
    share_fields = ["capital_event_id", "instrument_id"]
    canonical = pd.concat([table(old, "share_capital", fields=share_fields),
                           table(new, "share_capital", fields=share_fields)], ignore_index=True)
    canonical = canonical.drop_duplicates("capital_event_id").set_index("capital_event_id")["instrument_id"]
    columns = ["ID", "TICKER_SYMBOL", "CHANGE_DATE", "PUBLISH_DATE", "FLOAT_SHARES"]
    raw = pd.concat([pd.read_parquet(path, columns=columns) for path in share_sources(old, new)], ignore_index=True)
    raw = raw.drop_duplicates()
    conflict = raw.duplicated("ID", keep=False)
    # The retained historical source row wins repeated record IDs. A company
    # can have more than one listing. Its event ticker resolves the security.
    raw = raw.drop_duplicates("ID", keep="first").copy()
    raw["source_record_id"] = "equ_shares_change:" + raw["ID"].astype(str)
    raw["canonical_instrument"] = raw["source_record_id"].map(canonical)
    raw["instrument_id"] = raw["TICKER_SYMBOL"].map(stable_tickers)
    direct = raw["instrument_id"].notna()
    reassigned = direct & raw["canonical_instrument"].notna() & raw["canonical_instrument"].ne(raw["instrument_id"])
    recovered = direct & raw["canonical_instrument"].isna()
    shares = raw.rename(columns={"CHANGE_DATE": "effective_from", "PUBLISH_DATE": "known",
                                  "FLOAT_SHARES": "tradable_shares"})
    shares = dated(shares.loc[direct].copy(), "effective_from", "known")
    shares = shares.sort_values(["effective_from", "known", "source_record_id"], kind="stable")
    groups = dict(tuple(shares.dropna(subset=["known", "effective_from"]).groupby("instrument_id", sort=False)))
    actions = pd.concat([table(old, "corporate_actions"), table(new, "corporate_actions")], ignore_index=True)
    actions = dated(actions.drop_duplicates("event_id", keep="first").copy(), "ex_date", "announced_at")
    known_action = actions.loc[actions["ex_date"].notna() & actions["announced_at"].le(actions["ex_date"])
                               & actions["status"].eq("active")]
    action_by_code = known_action.groupby("instrument_id")["ex_date"].unique().to_dict()
    st = pd.concat([table(old, "special_treatment"), table(new, "special_treatment")], ignore_index=True)
    st = dated(st.drop_duplicates("source_record_id", keep="first").copy(),
               "effective_from", "effective_to", "known_at")
    st["first"] = st[["effective_from", "known_at"]].max(axis=1)
    st["last"] = st["effective_to"].fillna(pd.Timestamp(CUTOFF))
    st_groups = {code: list(zip(frame["first"], frame["last"]))
                 for code, frame in st.dropna(subset=["first"]).groupby("instrument_id")}
    return groups, listing.set_index("instrument_id")["list_date"], action_by_code, st_groups, {
        "capital_event_rows": len(shares), "conflicting_version_rows": int(conflict.sum()),
        "events_corrected_to_announced_security": int(reassigned.sum()),
        "events_recovered_from_raw_explicit_ticker": int(recovered.sum()),
        "unmapped_non_universe_event_rows": int((~direct).sum()),
        "capital_events_no_announcement": int(shares["known"].isna().sum()),
        "corporate_actions": len(actions), "actions_known_by_ex_date": len(known_action),
    }


def circulating_shares(dates, events):
    """Both event-effective and available, ordered by effective date and vintage."""
    result = np.full(len(dates), np.nan)
    if events is not None:
        for event in events.itertuples(index=False):
            first = max(event.effective_from, event.known + pd.Timedelta(days=1))
            result[dates.searchsorted(first):] = event.tradable_shares
    return result


def load_candidate_inputs(prepared):
    tables = {}
    extra = ["g0_turnover", "g0_ret_1d", "h8_pullback_from_20d_high", "h8_amount_zscore"]
    forward = dated(pd.read_parquet(prepared / "candidates.parquet"))
    for name, head in HEADS.items():
        train_cols = KEYS + list(head.features) + [head.target, head.label_end_column]
        train = dated(pd.read_parquet(head.panel_dir / "training_panel.parquet", columns=train_cols))
        test = dated(pd.read_parquet(head.panel_dir / "candidate_panel.parquet", columns=train_cols + extra))
        new = forward.loc[forward["trade_date"].ge(BRIDGE)].reindex(columns=test.columns)
        test = pd.concat([test.loc[test["trade_date"].lt(BRIDGE)], new], ignore_index=True)
        if test.duplicated(KEYS).any() or train.duplicated(KEYS).any():
            raise ValueError(f"duplicate keys in {name} frozen candidate/fit panels")
        tables[name] = (train, test)
    return tables


def gap_panel(candidates, raw, days):
    """Use the actual opening quote and reference price without full-day volume."""
    positions = days.searchsorted(candidates["trade_date"])
    next_day = np.full(len(positions), np.datetime64("NaT"), dtype="datetime64[ns]")
    eligible = positions + 1 < len(days)
    next_day[eligible] = days[positions[eligible] + 1].to_numpy()
    selected = candidates[KEYS].assign(next_day=next_day)
    chosen = raw[KEYS + ["open", "pre_close", "paused"]].rename(columns={"trade_date": "next_day"})
    selected = selected.merge(chosen, on=["next_day", "instrument_id"], how="left", validate="many_to_one")
    known_open = selected["open"].gt(0) & selected["pre_close"].gt(0) & selected["paused"].eq(False)
    return selected[KEYS].assign(open_gap=(selected["open"] / selected["pre_close"] - 1).where(known_open))


def source_manifest(old, new, prepared, output):
    """Hash every reused physical partition and retain its exact source location."""
    names = ["daily_raw", "daily_post_adjusted", "trade_calendar", "instruments",
             "share_capital", "corporate_actions", "special_treatment", "daily_valuation",
             "daily_limit_events", "daily_money_flow", "industry_membership", "market_rules"]
    files = [(snapshot.metadata.dataset_id, path) for snapshot in (old, new)
             for name in names for path in sorted((snapshot.path / name).rglob("*.parquet"))]
    files.extend(("Hermes raw share announcements", path) for path in share_sources(old, new))
    for head in HEADS.values():
        files.extend((head.name, head.panel_dir / f"{kind}_panel.parquet") for kind in ("training", "candidate"))
    files.extend(("Round27 prepared", f) for f in sorted(prepared.iterdir()) if f.is_file())
    records = []
    for source, path in files:
        if path.is_file():
            records.append({"source": source, "path": str(path), "file": path.name, "bytes": path.stat().st_size,
                            "sha256": sha256_file(path),
                            "rows": pq.ParquetFile(path).metadata.num_rows if path.suffix == ".parquet" else None})
    pd.DataFrame(records).to_csv(output / "source_files.csv", index=False)
    return digest([(row["source"], row["file"], row["sha256"]) for row in records])


def data_inventory(project, out):
    import json
    import zyquant
    old, new, prepared = sources(project)
    archived_manifest = json.loads((prepared / "manifest.json").read_text())
    for row in archived_manifest["files"]:
        if sha256_file(prepared / row["path"]) != row["sha256"]:
            raise ValueError(f"Round 27 verified input changed: {row['path']}")
    days = calendar(old, new)
    out.mkdir(parents=True, exist_ok=True)
    version = source_manifest(old, new, prepared, out)
    dates = {str(year): int((days.year == year).sum()) for year in sorted(set(days.year))}
    payload = {
        "version": version, "zyquant": zyquant.__version__, "discovered_utc": datetime.now(timezone.utc).isoformat(),
        "archive_snapshot": old.metadata.fingerprint, "extension_snapshot": new.metadata.fingerprint,
        "sessions_per_year": dates, "first_session": str(days[0].date()), "last_session": str(days[-1].date()),
        "vendor_raw": {"source": "Hermes mkt_equd + limits + halt status", "prices": "CNY/share",
                       "amount": "CNY", "volume": "shares", "available_at": "exchange session close, opening quote at open"},
        "vendor_adjusted": {"source": "Hermes ACCUM_ADJ_FACTOR_2", "revision": "current snapshot, cross-session ratios checked"},
        "circulating_shares": {"source": "Hermes equ_shares_change.FLOAT_SHARES as canonical circulating_shares",
                               "available_at": "original announcement date, conservative next date; effective date also required",
                               "revision": "historical snapshot preferred for repeated IDs; immutable vintage not independently proved"},
        "limit_status": {"source": "Hermes daily limit pair and historical ST, board date regimes; no D+1 field"},
        "minute_industry_money_flow_options": "Prepared Round 27 validated snapshot and exact legacy candidate panels; provider-vintage limitations inherited",
        "recovery": "Existing verified Round 27 recoveries precede this round. Missing session and factor reasons are checked at recompute.",
    }
    write_json(out / "data_manifest.json", payload)
    return payload


def materialize(project, root, *, candidate_keys=None):
    old, new, prepared = sources(project)
    days = calendar(old, new)
    tables = load_candidate_inputs(prepared)
    candidates = pd.concat([frame[KEYS] for pair in tables.values() for frame in pair]).drop_duplicates()
    candidates = candidates.loc[candidates["trade_date"].between("2015-01-01", CUTOFF)]
    if candidate_keys is not None:
        candidates = candidate_keys[KEYS].drop_duplicates().copy()
    ids = set(candidates["instrument_id"])
    raw = _range(old, new, "daily_raw", RAW_COLUMNS)
    uncovered = days.difference(pd.DatetimeIndex(raw["trade_date"].unique()))
    if len(uncovered):
        raise RuntimeError(f"Missing whole-session Hermes bars: {list(uncovered.date)}")
    # Full-market rows (including held names), preserving the official engine's source.
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    write_parquet(data / "market.parquet", raw.loc[raw["trade_date"].ge("2017-12-01"), CORE_MARKET])
    coverage = raw.groupby("trade_date").agg(bars=("instrument_id", "size"), paused=("paused", "sum"),
                                            volumes=("volume", "count"), limits=("limit_up", "count"))
    coverage.to_csv(root / "audit" / "market_daily_coverage.csv")
    raw = raw.loc[raw["instrument_id"].isin(ids)].copy()
    gap = gap_panel(candidates, raw, days)
    write_parquet(data / "open_gap.parquet", gap)
    adjustments = _range(old, new, "daily_post_adjusted", KEYS + ["adjustment_factor", "close_post"])
    adjustment_days = days.difference(pd.DatetimeIndex(adjustments["trade_date"].unique()))
    adjustments = adjustments.loc[adjustments["instrument_id"].isin(ids)]
    raw = raw.merge(adjustments, on=KEYS, how="left", validate="one_to_one")
    is_adjusted = (raw["close"].gt(0) & raw["close_post"].gt(0))
    as_expected = np.isclose(raw["close_post"], raw["close"] * raw["adjustment_factor"], rtol=1e-8, atol=1e-6)
    bad_adjustment = is_adjusted & ~as_expected
    raw.loc[bad_adjustment, "adjustment_factor"] = np.nan
    raw = raw.drop(columns="close_post")
    cap, listing, actions, special, counts = reference_tables(old, new)
    candidate_groups = {code: pd.DatetimeIndex(block["trade_date"]).sort_values()
                        for code, block in candidates.groupby("instrument_id", sort=False)}
    rows, convention = [], Counter()
    for instrument, block in raw.groupby("instrument_id", sort=False):
        if instrument not in candidate_groups:
            continue
        local = block.set_index("trade_date").reindex(days)
        local["circulating_shares"] = circulating_shares(days, cap.get(instrument))
        results, review = compute_instrument(local, candidate_groups[instrument], instrument,
                                             listing.get(instrument), actions.get(instrument, []),
                                             special.get(instrument, []))
        rows.extend(results)
        convention.update(review)
    panel = pd.DataFrame(rows).sort_values(KEYS).reset_index(drop=True)
    panel = candidates.merge(panel, on=KEYS, how="left", validate="one_to_one")
    for factor in FEATURES:
        status = f"{factor.lower()}_status"
        panel[status] = panel[status].fillna("NO_INSTRUMENT_BARS")
    write_parquet(root / "factors" / "factor_panel.parquet", panel)
    annual = panel.assign(year=panel["trade_date"].dt.year)
    counts["verified_adjustment"] = dict(convention)
    counts["adjusted_close_multiplication_mismatches"] = int(bad_adjustment.sum())
    counts["absent_full_adjustment_sessions"] = list(adjustment_days.strftime("%Y-%m-%d"))
    counts["factor_panel_sha256"] = sha256_file(root / "factors" / "factor_panel.parquet")
    counts["factor_rows"] = len(panel)
    counts["status"] = "RECOMPUTED"
    for code, feature in FEATURES.items():
        flag = f"{code.lower()}_status"
        annual.groupby(["year", flag], dropna=False).size().rename("rows").to_csv(root / "factors" / f"{code}_missing_reasons.csv")
        counts[feature] = float(panel[feature].notna().mean())
    write_json(root / "audit" / "factor_recompute.json", counts)
    write_json(root / "audit" / "recovery.json", {
        "steps": ["DISCOVER local archived data and full partition hashes", "RECOVER reuse Round27 authorized extension",
                  "VALIDATE complete raw exchange dates, keys, adjusted-price identity, original announcements",
                  "RECOMPUTE session-aligned factor panel and reason-coded missing values"],
        "new_remote_downloads": 0, "all_raw_exchange_sessions_present": True,
        "recovery_status": "Recovered explicit historical security mappings from archived original Hermes share announcements",
        "share_event_mappings_corrected": counts["events_corrected_to_announced_security"],
        "raw_share_events_added": counts["events_recovered_from_raw_explicit_ticker"],
        "source_column": "equ_shares_change.FLOAT_SHARES, canonical circulating_shares (distinct from free_float_shares)",
        "superseded_evidence": "Initial run kept under private/pre_share_recovery, entire matrix rerun on corrected input.",
        "missing_adjustment_exchange_sessions": counts["absent_full_adjustment_sessions"],
        "record_level_missing_policy": "keep NaN, publish counts; no price filling by Round28",
    })
    return counts
