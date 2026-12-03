"""Recover the native six-column v1 panel through the full 2026 window."""

from datetime import date, datetime, timezone
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from first_board_hermes.candidate_alignment import apply_ai071_candidate_filters
from first_board_hermes.dataset import _attach_direct_features, _compute_daily_features
from first_board_hermes.labels import attach_exit_aligned_labels
from first_board_hermes.universe import eligibility_mask, resolve_daily_members

from core.paths import FS00263_FEATURES
from core.round27.features import RAW_COLUMNS, _market_frames, _microstructure, minute_features
from core.round27.hermes import _module
from core.round27.io import write_json, write_parquet
from core.round28.contract import digest
from core.round28.data import _range, dated, sources, table
from core.stock_readonly import sha256_file

from .contract import MATURITY, OOS_BRIDGE, TARGET, specification
from .legacy import read_archive

KEYS = ["trade_date", "instrument_id"]
CENTRAL = "2026-07-01"
END = date(2026, 11, 30)


def link_input(path, source):
    if path.is_symlink() and path.resolve() != source.resolve():
        raise RuntimeError(f"unexpected symlink at {path.name}")
    if not path.exists():
        path.symlink_to(source)
    if sha256_file(path) != sha256_file(source):
        raise RuntimeError(f"registered input differs for {path.name}")


def inventory(project, root, identity):
    market = project / "result/round28/data/market.parquet"
    prior = json.loads((project / "result/round28_1/audit/round28_reuse.json").read_text())
    if sha256_file(market) != prior["market_sha256"]:
        raise RuntimeError("Previously verified full-market input changed")
    link_input(root / "data/market.parquet", market)
    registered = {}
    for name in ("round28", "round29"):
        factor = project / f"result/{name}/factors/factor_panel.parquet"
        origin = project / f"result/{name}/audit" / ("factor_recompute.json" if name == "round28" else "factor_construction.json")
        approved = json.loads(origin.read_text())
        if sha256_file(factor) != approved["factor_panel_sha256"]:
            raise RuntimeError(f"{name} migrated factor inputs do not match the archive")
        registered[name] = {"factor_panel_sha": sha256_file(factor), "audit_sha": sha256_file(origin),
                            "contract_sha": sha256_file(project / f"result/{name}/audit/preregistration.json")}
    old, latest, prior_prepared = sources(project)
    inflow = project / "result/round27/inputs/hermes_supplement/manifest.json"
    components = {"round27_prepared_manifest": sha256_file(prior_prepared / "manifest.json"),
                  "round27_microstructure_manifest": sha256_file(inflow),
                  "full_market_sha256": sha256_file(market), "old_hermes": old.metadata.fingerprint,
                  "extension_hermes": latest.metadata.fingerprint}
    source_hashes = {**registered, "inputs": components}
    contract = specification(identity, source_hashes)
    contract["identity_hash"] = identity["identity_sha256"]
    contract["sha256"] = digest(contract)
    path = root / "audit/preregistration.json"
    if path.exists() and json.loads(path.read_text())["sha256"] != contract["sha256"]:
        raise RuntimeError("Round30 preregistration mismatch")
    if not path.exists():
        write_json(path, contract)
    registration = root / "audit/data_requirements.json"
    if registration.exists():
        return contract
    write_json(registration, {
        "registered_sha256": contract["sha256"], "scope": "2013..2026-11-30 buffer; v1 training from 2015 and forecasting through November 2026",
        "registered_utc": datetime.now(timezone.utc).isoformat(),
        "daily": "Hermes daily_raw OHLC CNY, volume in shares, amount CNY, historical limits and pause; daily_post_adjusted",
        "PIT": "Hermes SW first-level industry known/effective dates, original capital FLOAT_SHARES, market_cap CNY same-day availability",
        "minute": "AmazingData stock-day history archived for close-limit names, through July 24; Round27 cache thereafter",
        "legacy": "byte-verified panels in v1_identity.json and Round28/29 factor sources from preregistration.json"})
    return contract


def extension(project, root, identity):
    old, new, prepared = sources(project)
    base_inputs = project / "result/round27/inputs"
    reference = pd.read_parquet(prepared / "candidates.parquet")
    q = pd.read_parquet(prepared / "calendar.parquet")
    raw, post, days, recent = _market_frames(new, q, date.fromisoformat(CENTRAL))
    daily = _compute_daily_features(raw, post, days)
    after = daily["trade_date"].ge(OOS_BRIDGE)
    hard = daily.loc[after & daily["is_first_board_hard"]].copy()
    hard = _attach_direct_features(hard, new, date.fromisoformat(CENTRAL), END, new.metadata.as_of_date, include_money_flow=False)
    st = table(new, "special_treatment")
    membership = pd.DataFrame({"universe_id": "CN_ALL_A", "instrument_id": hard["instrument_id"].unique(),
                               "effective_from": pd.Timestamp(CENTRAL), "effective_to": pd.NaT})
    known = resolve_daily_members(membership, st, hard["trade_date"].dt.date.unique())
    hard["universe_eligible"] = eligibility_mask(hard["trade_date"], hard["instrument_id"], known)
    sample, _, filter_audit = apply_ai071_candidate_filters(hard, daily, days)
    del hard, raw, post
    compare = sample[KEYS].merge(reference.loc[reference["trade_date"].ge(OOS_BRIDGE), KEYS],
                                 on=KEYS, how="outer", indicator=True, validate="one_to_one")
    # Warm up the industry hard-board lookback on the full-market close-limit
    # selection, with dates and actual prior touches independent of candidate filters.
    market = _range(old, new, "daily_raw", RAW_COLUMNS, start=date(2026, 4, 1))
    valid = market["volume"].gt(0) & market["paused"].eq(False) & market["limit_up"].gt(0)
    wanted = market.loc[valid & market["close"].ge(market["limit_up"]-1e-4), KEYS + ["limit_up"]]
    seal_cols = KEYS + ["limit_type", "close_limit_value", "max_limit_value"]
    past = dated(table(old, "daily_limit_events", start=date(2026, 4, 1), end=date(2026, 7, 24), fields=seal_cols))
    later = dated(table(new, "daily_limit_events", start=date(2026, 7, 25), end=END, fields=seal_cols))
    limit = pd.concat([past, later], ignore_index=True)
    limit = seal_source(project, root, limit, sample)
    up = limit.loc[limit["limit_type"].str.lower().eq("up")].copy()
    up["h5_close_limit_retention"] = up["close_limit_value"] / up["max_limit_value"].where(up["max_limit_value"].ne(0))
    industry = _module("build_first_board_single_model_assets")
    industries = industry.compute_industry_features(wanted, limit, market, table(new, "industry_membership"), days)
    micro = _microstructure(base_inputs / "hermes_supplement", sample)
    minutes = minute_features(base_inputs / "minutes", sample[KEYS + ["limit_up"]])
    asset = sample[KEYS + ["g0_amt_vs_5", "cal_idx"]].copy()
    for block, fields in [
        (minutes, ["fb_limit_close_minute_ratio"]), (up, ["h5_close_limit_retention"]),
        (micro, ["h1_last15m_volume_ratio"]), (industries, ["ind_first_board_count_log", "ind_stock_seal_quality_rank"]),
    ]:
        asset = asset.merge(block[KEYS+fields], on=KEYS, how="left", validate="one_to_one")
    label_market = daily.loc[daily["trade_date"].ge(OOS_BRIDGE)]
    labeled, label_audit = attach_exit_aligned_labels(asset, label_market)
    fields = KEYS + list(FS00263_FEATURES) + [TARGET, MATURITY]
    test = read_archive(identity, "candidate_panel", ["h6_weighted_close_skew"])
    if test["trade_date"].max() != pd.Timestamp(CENTRAL):
        raise AssertionError("Unexpected v1 archive end")
    candidate = pd.concat([test, labeled[fields]], ignore_index=True)
    if candidate.duplicated(KEYS).any():
        raise AssertionError("Duplicate v1 candidate keys")
    candidate = candidate.sort_values(KEYS).reset_index(drop=True)
    write_parquet(root / "data/candidates.parquet", candidate)
    train = read_archive(identity, "training_panel")
    write_parquet(root / "data/training.parquet", train)
    report = {"status": "COMPLETE", "frozen_candidate_rows": len(test), "forward_rebuilt_rows": len(labeled),
              "forward_key_comparison_round27_independent": {k: int(v) for k, v in compare["_merge"].value_counts().items()},
              "original_2026_model_train_only_2023_2025": True, "bridge_first_rebuilt_day": OOS_BRIDGE,
              "phase_end_labels": label_audit, "filters": filter_audit,
              "coverage": {feature: {"archive": float(test[feature].notna().mean()),
                                     "extension": float(labeled[feature].notna().mean())} for feature in FS00263_FEATURES},
              "inputs": {f: sha256_file(root / f"data/{f}") for f in ("candidates.parquet", "training.parquet", "market.parquet")}}
    write_json(root / "audit/v1_forward.json", report)
    return report


def factor_keys(root):
    candidate = pd.read_parquet(root / "data/candidates.parquet", columns=KEYS)
    train = pd.read_parquet(root / "data/training.parquet", columns=KEYS)
    return pd.concat([candidate, train]).drop_duplicates().loc[lambda x: x["trade_date"].ge("2015-01-01")]             .sort_values(KEYS).reset_index(drop=True)


def seal_source(project, root, limit, candidates):
    """Fill vendor snapshot gaps for whole affected sessions before industry ranking."""
    checked = root/"audit/seal_source_recheck.json"
    present = limit.loc[limit["limit_type"].eq("up") & limit["close_limit_value"].notna() & limit["max_limit_value"].gt(0), KEYS]
    comparison = candidates[KEYS].merge(present, on=KEYS, how="left", indicator=True, validate="one_to_one")
    holes = comparison.loc[comparison["_merge"].eq("left_only"), KEYS]
    result = {"missing_preliminary_candidate_rows":len(holes), "table":"Hermes mkt_limit_ind",
              "fields":["LIMIT_TYPE","LIMIT_VALUE_CLOSE","LIMIT_VALUE_MAX"]}
    if holes.empty:
        write_json(checked, {**result,"status":"COMPLETE"})
        return limit
    config = {}
    env_path = Path.home()/".config"/"hermes.env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            key, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and key in {"HERMES_CLICKHOUSE_URL","HERMES_CLICKHOUSE_USER","HERMES_CLICKHOUSE_PASSWORD"}:
                config[key] = value.strip().strip("\"'")
    token = [os.getenv(f"HERMES_CLICKHOUSE_{k}", config.get(f"HERMES_CLICKHOUSE_{k}")) for k in ("URL","USER","PASSWORD")]
    days = pd.DatetimeIndex(holes["trade_date"].unique()).sort_values()
    dest = root/"data"/"seal_sessions_recheck.tsv"
    if all(token) and not dest.exists():
        actual = ",".join(f"'{d.date()}'" for d in days)
        sql = ("SELECT TRADE_DATE,TICKER_SYMBOL,EXCHANGE_CD,LIMIT_TYPE,LIMIT_VALUE_CLOSE,LIMIT_VALUE_MAX,UPDATE_TIME "
               f"FROM hermes.mkt_limit_ind FINAL WHERE _is_deleted=0 AND toString(TRADE_DATE) IN ({actual})")
        try:
            _module("extract_first_board_microstructure_clickhouse")._query(*token, sql, dest)
        except (OSError, RuntimeError) as exc:
            result["download"] = type(exc).__name__
    if dest.exists():
        repairs = pd.read_csv(dest, sep="\t", na_values=[r"\N"], dtype={"TICKER_SYMBOL":str,"LIMIT_TYPE":str})
        result["download"] = "HERMES_HTTP"
    else:
        paths = [project/"result/round27/inputs/hermes_supplement"/f"mkt_limit_ind-{month}.tsv"
                 for month in days.to_period("M").unique()]
        repairs = pd.concat([pd.read_csv(path, sep="\t", na_values=[r"\N"], dtype={"TICKER_SYMBOL":str,"LIMIT_TYPE":str})
                             for path in paths], ignore_index=True)
        repairs = repairs.loc[repairs["_is_deleted"].eq(0)]
        result["download"] = "REUSED_AUTHORIZED_ROUND27_HTTP_EXPORT"
    repairs = repairs.rename(columns={"TRADE_DATE":"trade_date","LIMIT_VALUE_CLOSE":"close_limit_value",
                                     "LIMIT_VALUE_MAX":"max_limit_value","LIMIT_TYPE":"limit_type"})
    repairs["trade_date"] = pd.to_datetime(repairs["trade_date"])
    repairs["instrument_id"] = repairs["TICKER_SYMBOL"].str.zfill(6) + "." + repairs["EXCHANGE_CD"]
    repairs["limit_type"] = repairs["limit_type"].str.lower().replace({"01":"up","1":"up","u":"up","02":"down","2":"down","d":"down"})
    repairs = repairs.loc[repairs["trade_date"].isin(days) & repairs["limit_type"].eq("up")]
    repairs = repairs.sort_values("UPDATE_TIME").drop_duplicates(KEYS+["limit_type"],keep="last")
    repairs = repairs[limit.columns]
    keys = KEYS+["limit_type"]
    before = limit.set_index(keys)
    patch = repairs.set_index(keys)
    missing_insertions = patch.index.difference(before.index)
    merged = before.combine_first(patch).reset_index()
    up = merged.loc[merged["limit_type"].eq("up") & merged["close_limit_value"].notna() & merged["max_limit_value"].gt(0), KEYS]
    recovered = holes.merge(up, on=KEYS, how="inner", validate="one_to_one")
    result.update({"status":"COMPLETE" if len(recovered)==len(holes) else "PARTIAL_MISSING_SOURCE",
                   "source_rows_whole_sessions":len(repairs),"new_up_limit_records":len(missing_insertions),
                   "recovered_candidate_rows":len(recovered),"remaining_missing_rows":len(holes)-len(recovered),
                   "first_date":str(days[0].date()),"last_date":str(days[-1].date()),
                   "checked_utc":datetime.now(timezone.utc).isoformat()})
    if dest.exists():
        result["source_sha256"] = sha256_file(dest)
    write_json(checked, result)
    return merged
