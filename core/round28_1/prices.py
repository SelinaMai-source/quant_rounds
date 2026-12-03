"""Shared daily price diagnostics and the F3 adjustment blind-spot check."""

from pathlib import Path

import numpy as np
import pandas as pd

from core.round27.features import RAW_COLUMNS
from core.round27.io import write_json, write_parquet
from core.round28.data import _range, calendar, dated, sources, table
from core.round28.factors import KEYS


def panels(project, old_run, raw_start="2013-01-01"):
    old, new, _ = sources(project)
    raw = _range(old, new, "daily_raw", RAW_COLUMNS, start=pd.Timestamp(raw_start).date())
    adj = _range(old, new, "daily_post_adjusted", KEYS + ["adjustment_factor", "close_post"],
                 start=pd.Timestamp(raw_start).date())
    bars = raw.merge(adj, on=KEYS, how="left", validate="one_to_one")
    prices = bars.sort_values(["instrument_id", "trade_date"]).reset_index(drop=True)
    days = calendar(old, new)
    prices["cal_idx"] = days.get_indexer(prices["trade_date"])
    prices["open_post"] = prices["open"] * prices["adjustment_factor"]
    return prices, days


def rebuild_h8(prices, original, root):
    target = "h8_pullback_from_20d_high"
    traded = prices["paused"].eq(False) & prices["volume"].gt(0) & prices["close_post"].notna()
    valid = prices.loc[traded, KEYS + ["close_post"]].copy()
    rolling = valid.groupby("instrument_id", sort=False)["close_post"].rolling(20, min_periods=20).max()
    highest = rolling.reset_index(level=0, drop=True)
    valid["h8_reconstructed"] = valid["close_post"] / highest.replace(0, np.nan) - 1.0
    compare = original[KEYS + [target]].merge(valid[KEYS + ["h8_reconstructed"]], on=KEYS, how="left", validate="one_to_one")
    paired = compare[[target, "h8_reconstructed"]].dropna()
    delta = (paired[target] - paired["h8_reconstructed"]).abs()
    match = np.isclose(paired[target], paired["h8_reconstructed"], atol=1e-9, rtol=1e-7)
    mode = "VERIFIED_FULL" if match.all() and len(paired) else "COMMON_DATES_ONLY"
    compare["h8_final"] = compare[target].combine_first(compare["h8_reconstructed"]) if mode == "VERIFIED_FULL" else compare[target]
    write_json(root / "audit/h8_reconstruction.json", {
        "status": mode, "formula": "D post-adjusted close / maximum post-adjusted close of last 20 traded observations including D − 1",
        "paired": len(paired), "within_tolerance": int(match.sum()), "max_absolute_delta": float(delta.max()) if len(delta) else None,
        "extension_finite": int((compare[target].isna() & compare["h8_final"].notna()).sum()),
        "clock": "D close, traded observations only, same first_board_hermes.expansion_factors definition"})
    return compare[KEYS + ["h8_final"]]


def check_adjustments(project, root, prices, factors):
    old, new, _ = sources(project)
    offsets = prices.groupby("instrument_id", sort=False)
    adjacent = prices["cal_idx"].sub(offsets["cal_idx"].shift()).eq(1)
    ref = offsets["close"].shift() / prices["pre_close"].where(prices["pre_close"].gt(0))
    ratio = prices["adjustment_factor"] / offsets["adjustment_factor"].shift()
    tradable = prices["paused"].eq(False) & prices["volume"].gt(0)
    fault = adjacent & tradable & np.isclose(ratio, 1, rtol=1e-7, atol=0) & np.isfinite(ref) & ~np.isclose(ratio, ref, rtol=.003, atol=0)
    anomalies = prices.loc[fault, KEYS + ["cal_idx", "open", "close", "pre_close", "adjustment_factor"]].assign(
        reference_ratio=ref.loc[fault], vendor_ratio=ratio.loc[fault])
    act = pd.concat([table(old, "corporate_actions"), table(new, "corporate_actions")], ignore_index=True)
    act = dated(act.drop_duplicates("event_id"), "ex_date", "announced_at")
    act = act.loc[act["announced_at"].le(act["ex_date"]) & act["status"].eq("active")]
    action_date = act.groupby(["instrument_id", "ex_date"]).agg(action_types=("event_type", lambda x: "/".join(sorted(set(x)))),
                                                                 cash=("cash_per_share", "sum"), shares=("share_ratio", "sum"))
    anomalies = anomalies.merge(action_date.reset_index().rename(columns={"ex_date": "trade_date"}), on=KEYS, how="left", validate="one_to_one")
    passed = factors.loc[factors["overhead_cost_mass"].notna(), KEYS]
    index = {k: np.sort(group["cal_idx"].to_numpy())
             for k, group in passed.merge(prices[KEYS + ["cal_idx"]], on=KEYS, validate="one_to_one").groupby("instrument_id")}
    anomalies["candidate_windows"] = 0
    for code, group in anomalies.groupby("instrument_id", sort=False):
        events = index.get(code, np.array([], dtype=int))
        values = group["cal_idx"].to_numpy()
        anomalies.loc[group.index, "candidate_windows"] = (
            events.searchsorted(values + 251, side="left") - events.searchsorted(values, side="left")
        )
    impacted = anomalies.loc[anomalies["candidate_windows"].gt(0)].copy()
    archives = [Path("/data1/Stock/data/acquisitions/hermes-cn-a-2010-20260724-v7-rebuild/raw"),
                new.path.parent / "raw"]
    checks = []
    affected_months = set(impacted["trade_date"].dt.to_period("M").astype(str))
    for archive in archives:
        for path in (archive / "mkt_equd").glob("part-*.parquet"):
            # V7 and Round27 normalized-input archival layouts both carry monthly files.
            marker = path.stem.removeprefix("part-")[:7]
            if marker not in affected_months:
                continue
            raw = dated(pd.read_parquet(path, columns=["TICKER_SYMBOL", "EXCHANGE_CD", "TRADE_DATE", "PRE_CLOSE_PRICE", "ACT_PRE_CLOSE_PRICE"])
                        .rename(columns={"TRADE_DATE": "trade_date"}))
            raw["instrument_id"] = raw["TICKER_SYMBOL"].astype(str).str.zfill(6) + "." + raw["EXCHANGE_CD"]
            relevant = raw.merge(impacted[KEYS], on=KEYS, validate="many_to_many")
            if len(relevant):
                checks.append(relevant[KEYS + ["PRE_CLOSE_PRICE", "ACT_PRE_CLOSE_PRICE"]].assign(source_partition=path.name))
    matched = pd.concat(checks, ignore_index=True) if checks else pd.DataFrame(columns=KEYS + ["PRE_CLOSE_PRICE", "ACT_PRE_CLOSE_PRICE", "source_partition"])
    details = impacted.merge(dated(matched), on=KEYS, how="left")
    write_parquet(root / "private/f3_adjustment_review.parquet", details)
    aggregate = details.groupby([details["trade_date"].dt.year.rename("year"), details["action_types"].fillna("NO_MATCHED_CORPORATE_ACTION")],
                                dropna=False).size().rename("observations")
    aggregate.to_csv(root / "diagnostics/f3_adjustment_review.csv")
    known = impacted["action_types"].notna()
    write_json(root / "audit/f3_adjustment_check.json", {
        "status": "REVIEW_DOCUMENTED", "near_unity_mismatch_all_candidate_instruments": len(anomalies),
        "inside_finite_F3_windows": len(impacted), "inside_windows_with_matching_announced_action": int(known.sum()),
        "cofinite_raw_pre_close_and_actual_pre_close": int(details[["PRE_CLOSE_PRICE", "ACT_PRE_CLOSE_PRICE"]].notna().all(axis=1).sum()),
        "review": "Action rows and conflicting reference-price fields are retained for individual verification; absent an evidenced action do not infer an adjustment error."})
    return impacted
