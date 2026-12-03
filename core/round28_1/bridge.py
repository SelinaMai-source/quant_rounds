"""Independently rebuild the bounded frozen bridge from archived inputs."""

import json
from datetime import date

import numpy as np
import pandas as pd
from xgboost import XGBRanker

from first_board_hermes.candidate_alignment import apply_ai071_candidate_filters
from first_board_hermes.dataset import _attach_direct_features, _compute_daily_features
from first_board_hermes.single_model import compute_minute_extension_factors, symmetric_change
from first_board_hermes.universe import eligibility_mask, resolve_daily_members

from core.round27.features import OLD_MINUTE, RAW_COLUMNS, _microstructure, _px_amount_corr
from core.round27.hermes import _module, supplement_table
from core.round27.io import write_json, write_parquet
from core.round28.data import dated, sources, table
from core.round28.factors import KEYS
from core.round7.contract import FIVE_FEATURES, FIVE_HEAD, TEN_HEAD, SEEDS
from core.round7.train import ensemble_rank_pct
from core.stock_readonly import sha256_file

from .contract import BRIDGE_DATES


def independently_rebuild(project, root, previous):
    old, latest, _ = sources(project)
    first, last = map(date.fromisoformat, BRIDGE_DATES)
    antecedent = date(2026, 3, 2)
    need_last = date(2026, 7, 2)
    market = dated(table(old, "daily_raw", start=antecedent, end=need_last, fields=RAW_COLUMNS))
    closes = market["volume"].gt(0) & market["paused"].eq(False) & market["limit_up"].gt(0) & market["close"].ge(market["limit_up"] - 1e-4)
    selection = market.loc[closes, [*KEYS, "limit_up"]].copy()
    wanted = selection.loc[selection["trade_date"].between(first.isoformat(), last.isoformat())]
    ids = wanted["instrument_id"].unique().tolist()
    raw = dated(table(old, "daily_raw", start=date(2010, 1, 1), end=need_last, fields=RAW_COLUMNS, instruments=ids))
    price = dated(table(old, "daily_post_adjusted", start=date(2010, 1, 1), end=need_last,
                        fields=KEYS + ["close_post"], instruments=ids))
    calendar = dated(table(old, "trade_calendar", start=date(2010, 1, 1), end=need_last))
    calendar = calendar.loc[calendar["exchange"].eq("XSHG"), ["trade_date"]].drop_duplicates().sort_values("trade_date")
    calendar["cal_idx"] = np.arange(len(calendar))
    daily = _compute_daily_features(raw, price, calendar)
    hard = daily.loc[daily["is_first_board_hard"] & daily["trade_date"].between(first.isoformat(), last.isoformat())].copy()
    hard = _attach_direct_features(hard, old, first, last, old.metadata.as_of_date, include_money_flow=False)
    st = table(old, "special_treatment")
    memberships = pd.DataFrame({"universe_id": "CN_ALL_A", "instrument_id": ids,
                                "effective_from": pd.Timestamp(first), "effective_to": pd.NaT})
    membership = resolve_daily_members(memberships, st, hard["trade_date"].dt.date.unique())
    hard["universe_eligible"] = eligibility_mask(hard["trade_date"], hard["instrument_id"], membership)
    candidates, detail, filter_report = apply_ai071_candidate_filters(hard, daily, calendar)
    date_of = calendar.set_index("cal_idx")["trade_date"]
    candidates["execution_date"] = (candidates["cal_idx"] + 1).map(date_of)
    opens = daily[KEYS + ["open", "pre_close", "paused"]].rename(columns={"trade_date": "execution_date"})
    candidates = candidates.merge(opens, on=["execution_date", "instrument_id"], suffixes=("", "_next"), validate="many_to_one")
    candidates["d1_open_gap"] = (candidates["open_next"] / candidates["pre_close_next"] - 1).where(
        candidates["open_next"].gt(0) & candidates["pre_close_next"].gt(0) & candidates["paused_next"].eq(False))
    minute_results, minutes_sources = [], []
    for day, target in candidates.groupby("trade_date"):
        path = OLD_MINUTE / f"trade_date={day.date()}" / "part.parquet"
        if not path.exists():
            continue
        minutes_sources.append({"date": str(day.date()), "sha256": sha256_file(path)})
        bars = dated(pd.read_parquet(path)).sort_values(["instrument_id", "bar_time"])
        bars = bars.loc[bars["instrument_id"].isin(target["instrument_id"])]
        sizes = bars.groupby("instrument_id").size()
        qualified = sizes.index[sizes.ge(240)]
        bars = bars.loc[bars["instrument_id"].isin(qualified)]
        picked = target.loc[target["instrument_id"].isin(qualified), KEYS + ["limit_up"]]
        if not picked.empty:
            ext = dated(compute_minute_extension_factors(bars, picked))
            evidence = pd.DataFrame([{"trade_date": day, "instrument_id": name,
                                      "g_prim_px_vol_corr": _px_amount_corr(grp)}
                                     for name, grp in bars.groupby("instrument_id")])
            minute_results.append(ext.merge(evidence, on=KEYS, validate="one_to_one"))
    minute = pd.concat(minute_results, ignore_index=True)
    supplement = project / "result/round27/inputs/hermes_supplement"
    # Use the same frozen vendor primitive adapter as the forward builder.
    micro = _microstructure(supplement, candidates)
    raw_micro = dated(supplement_table(supplement, "stock_microstructure"))
    raw_micro["ticker_symbol"] = raw_micro["ticker_symbol"].astype(str).str.zfill(6)
    raw_micro = raw_micro.sort_values("source_updated_at", kind="stable").drop_duplicates(["trade_date", "ticker_symbol"], keep="last")
    raw_micro = raw_micro.rename(columns={"PCV": "pcv_raw_delivery", "BCVP_15MIN": "bcvp_raw_delivery"})
    limits = dated(table(old, "daily_limit_events", start=antecedent, end=last,
                         fields=KEYS + ["limit_type", "first_limit_value", "last_limit_value", "close_limit_value"]))
    up = limits.loc[limits["limit_type"].str.lower().eq("up")].copy()
    up["h5_last_first_limit_value_change_sym"] = symmetric_change(up["last_limit_value"], up["first_limit_value"])
    money = dated(table(old, "daily_money_flow", start=first, end=last,
                        fields=KEYS + ["net_inflow_l", "retail_net_inflow", "turnover_value"]))
    denom = money["turnover_value"].replace(0, np.nan)
    money["h4_large_net_to_turnover"] = money["net_inflow_l"] / denom
    money["h4_retail_net_to_turnover"] = money["retail_net_inflow"] / denom
    builder = _module("build_first_board_single_model_assets")
    industries = builder.compute_industry_features(selection, limits, market, table(old, "industry_membership"), calendar)
    supplements = [(minute, ["g_prim_px_vol_corr", "fb_close_seal_streak_norm", "fb_last30_amount_ratio"]),
                   (micro, ["h1_consistent_buy_ratio", "h1_last15m_volume_ratio"]),
                   (up, ["h5_last_first_limit_value_change_sym"]), (money, ["h4_large_net_to_turnover", "h4_retail_net_to_turnover"]),
                   (industries, ["ind_seal_rate_excess"])]
    for block, columns in supplements:
        candidates = candidates.merge(block[KEYS + columns], on=KEYS, how="left", validate="one_to_one")
    old_frame = dated(pd.read_parquet(TEN_HEAD.panel_dir / "candidate_panel.parquet", columns=KEYS + list(FIVE_FEATURES)))
    old_frame = old_frame.loc[old_frame["trade_date"].between(first.isoformat(), last.isoformat())]
    new_frame = candidates[KEYS + list(FIVE_FEATURES)].replace([np.inf, -np.inf], np.nan)
    comparison = old_frame.merge(new_frame, on=KEYS, how="outer", suffixes=("_frozen", "_recomputed"), indicator=True)
    paired = comparison.loc[comparison["_merge"].eq("both")]
    per_feature = []
    for feature in FIVE_FEATURES:
        a, b = (paired[f"{feature}_{version}"] for version in ("frozen", "recomputed"))
        both = a.notna() & b.notna()
        exact = np.isclose(a, b, rtol=0, atol=1e-12)
        rounded = np.isclose(a, b, rtol=1e-5, atol=1e-7)
        per_feature.append({"feature": feature, "shared": len(paired), "both_finite": int(both.sum()),
                            "exact": int((both & exact).sum()), "rounding_only": int((both & ~exact & rounded).sum()),
                            "material_value_differences": int((both & ~rounded).sum()),
                            "frozen_missing_recomputed_finite": int((a.isna() & b.notna()).sum()),
                            "frozen_finite_recomputed_missing": int((a.notna() & b.isna()).sum()),
                            "max_absolute_delta": (a - b).abs().max()})
    pd.DataFrame(per_feature).to_csv(root / "diagnostics/bridge_fields.csv", index=False)
    all_scores = []
    model_rows = pd.read_csv(previous / "audit/model_hashes.csv")
    for head in (FIVE_HEAD, TEN_HEAD):
        required = list(head.features)
        scoped = model_rows.loc[model_rows["head"].eq(head.name) & model_rows["year"].eq(2026) & model_rows["variant"].eq("base")].set_index("seed")
        ensembles = []
        raw_scores = []
        for frame in (old_frame, new_frame):
            complete = frame.dropna(subset=required)
            scored = []
            for seed in SEEDS:
                path = previous / f"private/models/{scoped.loc[seed, 'cache_id']}/models/xgbranker_2023_2025_to_2026.json"
                model = XGBRanker(n_jobs=2)
                model.load_model(path)
                result = complete[KEYS].rename(columns={"trade_date": "signal_date"}).copy()
                result["score"] = model.predict(complete[required].to_numpy(dtype=np.float32))
                scored.append(result)
            ensembles.append(ensemble_rank_pct(scored))
            raw_scores.append(scored[0])
        keys = ["signal_date", "instrument_id"]
        same = ensembles[0].merge(ensembles[1], on=keys, suffixes=("_frozen", "_recomputed"))
        raw = raw_scores[0].merge(raw_scores[1], on=keys, suffixes=("_frozen", "_recomputed"))
        raw_rank_old, raw_rank_new = [
            f.sort_values(["signal_date", "score", "instrument_id"], ascending=[True, False, True])
             .assign(rank=lambda f: f.groupby("signal_date").cumcount() + 1)[keys + ["rank"]]
            for f in raw_scores]
        ranks = raw_rank_old.merge(raw_rank_new, on=keys, suffixes=("_frozen", "_recomputed"))
        all_scores.append({"head": head.name, "original_predicted": len(ensembles[0]), "recomputed_predicted": len(ensembles[1]),
                           "common_predicted": len(same), "changed_seed17_raw_scores": int(raw["score_frozen"].ne(raw["score_recomputed"]).sum()),
                           "changed_original_rank": int(ranks["rank_frozen"].ne(ranks["rank_recomputed"]).sum()),
                           "changed_ensemble_percentile": int(same["score_frozen"].ne(same["score_recomputed"]).sum()),
                           "changed_top1_identity": int(ranks["rank_frozen"].eq(1).ne(ranks["rank_recomputed"].eq(1)).sum()),
                           "raw_score_seed": 17, "ensemble_seed_count": len(SEEDS)})
    pd.DataFrame(all_scores).to_csv(root / "diagnostics/bridge_predictions.csv", index=False)
    write_parquet(root / "private/bridge_join_detail.parquet", comparison)
    write_parquet(root / "private/bridge_candidate_filters.parquet", detail)
    tv = new_frame.assign(ticker_symbol=new_frame["instrument_id"].str.split(".").str[0]).merge(
        raw_micro[["trade_date", "ticker_symbol", "pcv_raw_delivery", "bcvp_raw_delivery"]],
        on=["trade_date", "ticker_symbol"], how="left", validate="one_to_one")
    micro_diff = {}
    for normalized, delivered in [("h1_consistent_buy_ratio", "pcv_raw_delivery"), ("h1_last15m_volume_ratio", "bcvp_raw_delivery")]:
        aligned = tv[[normalized, delivered]].dropna()
        micro_diff[normalized] = {"cofinite": len(aligned), "same": int(np.isclose(aligned[normalized], aligned[delivered]).sum())}
    write_json(root / "audit/bridge.json", {"status": "COMPLETE", "window": BRIDGE_DATES, "reason": "frozen canonical candidate panel ends July 1",
               "same_candidates": int(comparison["_merge"].eq("both").sum()), "only_frozen": int(comparison["_merge"].eq("left_only").sum()),
               "only_rebuilt": int(comparison["_merge"].eq("right_only").sum()), "filters": filter_report, "minute_partitions": minutes_sources,
               "vendor_primitives": "PCV and BCVP are contemporaneous Hermes vendor primitives, independently joined from source by their stock-day keys",
               "vendor_delivery_crosscheck": micro_diff,
               "minute_formula_prior_evidence": sha256_file(previous / "audit/minute_definition.json"),
               "diagnostic_scope": "Bounded comparison; observed differences classified before deciding whether a feature was causally wrong."})
