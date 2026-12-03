"""Tie-aware IC, price-segment, funnel and full-precision accounting diagnostics."""

import json

import numpy as np
import pandas as pd

from first_board_hermes.baseline import daily_relevance, mean_daily_ndcg
from core.round27.io import write_json, write_parquet
from core.round28.analysis import partial_daily, spearman
from core.round28.contract import COSTS, HEADS, STAGES
from core.round28.data import calendar, sources
from core.round28.factors import KEYS
from core.round7.blend import fuse_predictions

from .bridge import independently_rebuild
from .contract import FIVE, FLAGS, REFERENCE
from .lots import book, decompose
from .prices import check_adjustments, panels, rebuild_h8

S0 = next(iter(COSTS))
ALPHA_KEYS = ["signal_date", "instrument_id"]


def tie_quintile(series, direction=1):
    """Use one average-rank bin for every exact factor-value tie."""
    rank = (series * direction).rank(method="average", na_option="keep")
    n = int(rank.notna().sum())
    return np.clip(np.floor((rank - .5) / max(n, 1) * 5) + 1, 1, 5).astype("Int64")


def period_labels(series):
    date = pd.to_datetime(series)
    return date.dt.year.astype(str).where(date.dt.year.lt(2026), date.dt.strftime("%Y-%m"))


def f3_evidence(old, root, h8):
    outputs, ties, shape = [], [], []
    for name, head in HEADS.items():
        raw = pd.read_parquet(old / "private" / f"{name}_diagnostics.parquet").merge(h8, on=KEYS, validate="one_to_one")
        raw["period"] = period_labels(raw["trade_date"])
        eligible = raw[list(head.features)].notna().all(axis=1)
        f3 = "overhead_cost_mass"
        controls = ["g1_ret_5", "h8_final"]
        for stage, (first, last) in STAGES.items():
            in_phase = raw["trade_date"].between(first, last)
            for pool, mask in (("raw_candidate", in_phase), ("formal_model", in_phase & eligible)):
                cand = raw.loc[mask].copy()
                cand.loc[cand[head.label_end_column].gt(last), head.target] = np.nan
                for day, block in cand.groupby("trade_date"):
                    finite = block[f3].dropna()
                    controls_present = block[controls].notna().all(axis=1)
                    conditional_n = int(block[[f3, head.target, *controls]].notna().all(axis=1).sum())
                    splits = tie_quintile(block[f3], direction=-1)
                    tw = block.assign(quantile=splits).dropna(subset=["quantile", head.target])
                    for g, sub in tw.groupby("quantile"):
                        shape.append({"date": day, "stage": stage, "head": name, "pool": pool,
                                      "quantile": int(g), "observations": len(sub), "mean_outcome": float(sub[head.target].mean())})
                    old_controls = ["g1_ret_5", "h8_pullback_from_20d_high"]
                    common = block.dropna(subset=old_controls)
                    outputs.append({"date": day, "period": block["period"].iloc[0], "stage": stage, "head": name, "pool": pool,
                                    "rows": len(block), "model_rows": int(block[list(head.features)].notna().all(axis=1).sum()),
                                    "factor_rows": len(finite), "control_rows": int(controls_present.sum()),
                                    "conditional_pairs": conditional_n, "label_rows": int(block[head.target].notna().sum()),
                                    "raw_ic": spearman(block[f3], block[head.target]),
                                    "conditional_ic": partial_daily(block, f3, head.target, controls),
                                    "common_dates_reconstructed_ic": partial_daily(common, f3, head.target, controls),
                                    "old_control_ic": partial_daily(block, f3, head.target, old_controls)})
                    ties.append({"date": day, "stage": stage, "head": name, "pool": pool, "unique": finite.nunique(),
                                 "zeros": int(finite.eq(0).sum()), "finite": len(finite),
                                 "rows_in_tie_groups": int(finite.duplicated(keep=False).sum()),
                                 "p01": finite.quantile(.01), "p99": finite.quantile(.99),
                                 "residual_mass_mean": block["f3_residual"].mean(),
                                 "residual_mass_p95": block["f3_residual"].quantile(.95)})
    d = pd.DataFrame(outputs)
    d.to_csv(root / "diagnostics/f3_ic_daily.csv", index=False)
    aggregate = {"rows": ("rows", "sum"), "model_rows": ("model_rows", "sum"), "factor_rows": ("factor_rows", "sum"),
                 "control_rows": ("control_rows", "sum"), "conditional_pairs": ("conditional_pairs", "sum"),
                 "raw_valid_days": ("raw_ic", "count"), "conditional_days": ("conditional_ic", "count"),
                 "old_valid_days": ("old_control_ic", "count"), "raw_ic": ("raw_ic", "mean"),
                 "conditional_ic": ("conditional_ic", "mean"), "old_control_ic": ("old_control_ic", "mean"),
                 "common_dates_reconstructed_ic": ("common_dates_reconstructed_ic", "mean")}
    for frequency in ("stage", "month"):
        keys = ["stage", "head", "pool"]
        if frequency == "month":
            d["month"] = d["date"].dt.strftime("%Y-%m")
            keys.append("month")
        summary = d.groupby(keys).agg(**aggregate).reset_index()
        summary["factor_coverage"] = summary["factor_rows"] / summary["rows"]
        summary["prediction_coverage"] = summary["model_rows"] / summary["rows"]
        summary["control_coverage"] = summary["control_rows"] / summary["rows"]
        summary.to_csv(root / f"diagnostics/f3_ic_by_{frequency}.csv", index=False)
    t = pd.DataFrame(ties)
    t["zero_rate"] = t["zeros"] / t["finite"]
    t["tie_row_rate"] = t["rows_in_tie_groups"] / t["finite"]
    t.to_csv(root / "diagnostics/f3_ties_daily.csv", index=False)
    pd.DataFrame(shape).to_csv(root / "diagnostics/f3_quintiles.csv", index=False)


def price_segments(signal, prices, days):
    date = signal["trade_date"]
    phase_cut = np.where(date.dt.year.lt(2026), np.datetime64("2025-12-31"), np.datetime64("2026-11-30"))
    d = signal.copy()
    ids = days.get_indexer(date)
    daily = prices.set_index(["cal_idx", "instrument_id"])
    columns = ["trade_date", "close_post", "open_post", "close", "open", "pre_close", "adjustment_factor",
               "paused", "volume", "low", "high", "limit_up", "limit_down"]
    for off in range(3):
        target = pd.MultiIndex.from_arrays([ids + off, signal["instrument_id"]], names=daily.index.names)
        block = daily[columns].reindex(target).reset_index(drop=True)
        d = pd.concat([d.reset_index(drop=True), block.add_suffix(f"_{off}")], axis=1)
    for step in (1, 2):
        clock = d[f"trade_date_{step}"].le(phase_cut)
        trade = d[f"paused_{step}"].eq(False) & d[f"volume_{step}"].gt(0)
        prior = d[f"close_{step - 1}"] / d[f"pre_close_{step}"].where(d[f"pre_close_{step}"].gt(0))
        mult = d[f"adjustment_factor_{step}"] / d[f"adjustment_factor_{step-1}"]
        valid = clock & trade & (d[f"close_post_{step}"] > 0) & (d[f"close_post_{step-1}"] > 0) & np.isclose(prior, mult, rtol=.003, atol=0)
        if step == 1:
            priced = valid & d["open_post_1"].gt(0)
            d["pre_buy_log"] = np.log(d["open_post_1"] / d["close_post_0"]).where(priced)
            d["buy_day_log"] = np.log(d["close_post_1"] / d["open_post_1"]).where(priced)
        else:
            d["day2_log"] = np.log(d["close_post_2"] / d["close_post_1"]).where(valid & d["buy_day_log"].notna())
    d["post_buy_fixed_log"] = d["buy_day_log"] + d["day2_log"]
    d["limit_band_observed"] = ((d["limit_up_1"] / d["pre_close_1"] - 1) * 100).round(0)
    d["observed_one_price_limit"] = d["high_1"].le(d["limit_down_1"] + .005) | d["low_1"].ge(d["limit_up_1"] - .005)
    with np.errstate(invalid="ignore", divide="ignore"):
        d["historical_day_range"] = (d["high_0"] - d["low_0"]) / d["pre_close_0"]
    return d


def baseline_diagnostics(project, root, old, prices):
    old_snap, new_snap, _ = sources(project)
    days = calendar(old_snap, new_snap)
    five, ten = [pd.read_parquet(old / "private/scopes" / f"{head}_base.parquet") for head in HEADS]
    gap = pd.read_parquet(old / "private/gaps.parquet")
    fused = fuse_predictions(five.rename(columns={"score": "score_five"}), ten.rename(columns={"score": "score_ten"}), gap)
    fused["fused_rank"] = fused.groupby("signal_date").cumcount() + 1
    original = pd.read_parquet(old / "private/five_diagnostics.parquet")
    original["legacy_features_valid"] = original[list(HEADS["five"].features)].notna().all(axis=1)
    legs = price_segments(original[KEYS + ["d1_open_gap", "turnover_raw", "legacy_features_valid"]], prices, days)
    legs = legs.merge(fused.rename(columns={"signal_date": "trade_date"}), on=KEYS, how="left", validate="one_to_one")
    day_stats, legs_stats, rejects, adverse, types = [], [], [], [], []
    for stage, (start, end) in STAGES.items():
        source = legs.loc[legs["trade_date"].between(start, end)].copy()
        source["period"] = period_labels(source["trade_date"])
        source["era"] = np.select([source["trade_date"].lt("2024"), source["trade_date"].lt("2026")], ["2018–2023", "2024–2025"], default="2026")
        path = old / stage / "books" / S0 / REFERENCE
        trace = book(root / stage / "books" / S0 / "R28_E0_SIZING_TRACE", "sizing")
        cols = ALPHA_KEYS + ["selection_rank"]
        e0_orders = book(path, "orders")
        p = e0_orders.loc[e0_orders["side"].eq("buy"), cols + ["status", "reason"]]
        traced = trace[cols + ["cash_cap", "target_fraction"]]
        p = p.merge(traced, on=cols, how="left", validate="one_to_one")
        event = source.merge(p.rename(columns={"signal_date": "trade_date"}), on=KEYS, how="left", validate="one_to_one")
        preview = np.minimum(np.maximum(event["open_1"] * 1.00123, event["low_1"]), event["high_1"])
        preview = np.minimum(np.maximum(preview, event["limit_down_1"].fillna(-np.inf)), event["limit_up_1"].fillna(np.inf))
        event["funded_slot"] = (event["cash_cap"] >= (preview * 100 * 1.00011)) & (preview > 0)
        event["known_tradable"] = (event["open_1"].gt(0) & event["volume_1"].gt(0) & event["paused_1"].eq(False)
                                   & ~(event["limit_up_1"].gt(0) & event["open_1"].ge(event["limit_up_1"] - .005)))
        for period, block in event.groupby("period"):
            ordered = block["selection_rank"].notna()
            filled = block["status"].eq("FILLED")
            q_eligible = block["legacy_features_valid"] & block["d1_open_gap"].ge(-.01)
            day_stats.append({"stage": stage, "period": period, "raw_legacy_candidate_count": len(block),
                              "legacy_mask_count": int(block["legacy_features_valid"].sum()), "open_gap_pass_count": int(q_eligible.sum()),
                              "planned_top_1_2": int(ordered.sum()), "prelot_budget_allows": int((ordered & block["funded_slot"]).sum()),
                              "priced_buyable_after_budget": int((ordered & block["funded_slot"] & block["known_tradable"]).sum()),
                              "filled": int(filled.sum()), "median_gap": block["d1_open_gap"].median(), "median_turnover": block["turnover_raw"].median(),
                              "median_range_volatility": block["historical_day_range"].median(),
                              "post_buy_return_p05": block["post_buy_fixed_log"].quantile(.05),
                              "post_buy_return_median": block["post_buy_fixed_log"].median()})
            for stage_mask, chosen in [("raw", block), ("gap_pass", block.loc[q_eligible]), ("planned", block.loc[ordered]), ("filled", block.loc[filled])]:
                for band, n in chosen["limit_band_observed"].value_counts(dropna=False).items():
                    types.append({"period": period, "pool": stage_mask, "observed_band_percent_rounded": band, "rows": int(n)})
            reject = block.loc[ordered & block["status"].eq("REJECTED"), "reason"].value_counts()
            rejects.extend({"stage": stage, "period": period, "reason": reason, "count": n} for reason, n in reject.items())
        for split in ("era", "period"):
            for period, block in event.groupby(split):
                for cap in (1, 2, 5, 999):
                    sample = block.loc[block["fused_rank"].le(cap)]
                    record = {"stage": stage, "dimension": split, "period": period, "through_rank": cap, "rows": len(sample)}
                    for col in ("pre_buy_log", "buy_day_log", "day2_log", "post_buy_fixed_log"):
                        record[f"{col}_n"] = sample[col].notna().sum()
                        record[f"{col}_mean"] = sample[col].mean()
                        record[f"{col}_p05"] = sample[col].quantile(.05)
                    legs_stats.append(record)
        trade = book(path, "trades").rename(columns={"signal_date": "trade_date"})
        joined = trade.merge(source[KEYS + ["era", "period", "trade_date_2", "close_post_2", "post_buy_fixed_log"]], on=KEYS, validate="one_to_one")
        sell = prices[KEYS + ["close_post"]].rename(columns={"trade_date": "actual_exit_date", "close_post": "actual_close_post"})
        joined = joined.merge(sell, on=["actual_exit_date", "instrument_id"], how="left", validate="many_to_one")
        joined["extended_log"] = np.log(joined["actual_close_post"] / joined["close_post_2"]).where(
            joined["actual_exit_date"].gt(joined["trade_date_2"]) & joined["post_buy_fixed_log"].notna())
        for split in ("era", "period"):
            for key, block in joined.groupby(split):
                adverse.append({"stage": stage, "dimension": split, "period": key, "closed": len(block),
                                "subsequent_hold_rows": block["extended_log"].notna().sum(), "extended_log_mean": block["extended_log"].mean(),
                                "mean_actual_net_ret": block["ret"].mean(), "actual_net_p05": block["ret"].quantile(.05),
                                "net_cash_pnl": block["net_pnl"].sum()})
    for fname, values in (("baseline_funnel", day_stats), ("baseline_price_segments", legs_stats),
                          ("baseline_buy_rejections", rejects), ("baseline_extended_holds", adverse),
                          ("baseline_observed_limit_bands", types)):
        pd.DataFrame(values).to_csv(root / f"diagnostics/{fname}.csv", index=False)
    write_parquet(root / "private/candidate_price_segments.parquet", legs)
    ranks = []
    for head, score in zip(HEADS.values(), (five, ten)):
        candidate = pd.read_parquet(old / "private" / f"{head.name}_diagnostics.parquet", columns=KEYS + [head.target, head.label_end_column])
        work = candidate.merge(score.rename(columns={"signal_date": "trade_date"}), on=KEYS, validate="one_to_one")
        work["period"] = period_labels(work["trade_date"])
        work["era"] = np.select([work["trade_date"].lt("2024"), work["trade_date"].lt("2026")], ["2018–2023", "2024–2025"], default="2026")
        eligible = (work["trade_date"].lt("2026") & work[head.label_end_column].le("2025-12-31")) | (
            work["trade_date"].ge("2026") & work[head.label_end_column].le("2026-11-30"))
        work = work.loc[eligible & work[head.target].notna()].copy()
        work["relevance"] = daily_relevance(work, target=head.target, n_bins=head.rank_n_bins)
        for dim in ("period", "era"):
            for key, block in work.groupby(dim):
                ic = block.groupby("trade_date").apply(lambda grp: spearman(grp["score"], grp[head.target]), include_groups=False)
                ranks.append({"head": head.name, "dimension": dim, "period": key, "rows": len(block), "valid_ic_days": ic.notna().sum(),
                              "rank_ic": ic.mean(), "ndcg": mean_daily_ndcg(block.rename(columns={"trade_date": "signal_date"}), k=int(head.eval_metric[-1]))})
    pd.DataFrame(ranks).to_csv(root / "diagnostics/baseline_oof.csv", index=False)


def lot_evidence(root, previous):
    account_rows = []
    for stage in STAGES:
        for fee in COSTS:
            folder = previous / stage / "books" / fee
            for name, code in FIVE.items():
                row, details = decompose(folder / REFERENCE, folder / code)
                write_parquet(root / "private" / "lot_details" / stage / fee / f"{name}.parquet", details.reset_index())
                account_rows.append({"stage": stage, "fee": fee, "factor": name, **row})
    pd.DataFrame(account_rows).to_csv(root / "diagnostics/lot_attribution.csv", index=False)


def diagnostics(project, root, old, resume):
    if not resume or not (root / "audit/bridge.json").exists():
        independently_rebuild(project, root, old)
    p = root / "data/adjusted_candidate_daily.parquet"
    h = root / "private/h8_rebuilt.parquet"
    blind = root / "audit/f3_adjustment_check.json"
    if not resume or not (p.exists() and h.exists() and blind.exists()):
        daily, _ = panels(project, old)
        f = pd.read_parquet(old / "factors/factor_panel.parquet")
        daily = daily.loc[daily["instrument_id"].isin(f["instrument_id"].unique())].reset_index(drop=True)
        model = pd.read_parquet(old / "private/ten_diagnostics.parquet")
        write_parquet(h, rebuild_h8(daily, model, root))
        write_parquet(p, daily.loc[daily["trade_date"].ge("2017-12-01")])
        check_adjustments(project, root, daily, f)
        del daily
    if not resume or not (root / "diagnostics/f3_ic_by_stage.csv").exists():
        f3_evidence(old, root, pd.read_parquet(h))
    if not resume or not (root / "diagnostics/baseline_funnel.csv").exists():
        baseline_diagnostics(project, root, old, pd.read_parquet(p))
    if not resume or not (root / "diagnostics/lot_attribution.csv").exists():
        lot_evidence(root, old)
    write_json(root / "audit/diagnostics.json", {"status": "COMPLETE", "new_models": 0, "data_downloads": 0,
               "trade_attribution": "lot = entry session + native sleeve + native cohort + instrument; exact execution fees and slippage",
               "price_legs": "verified post-adjusted log price segments under each phase cutoff, separate actual cash PnL",
               "ties": "average-rank quintiles never split a factor tie; official score stable instrument-ID tie break unchanged", **FLAGS})
