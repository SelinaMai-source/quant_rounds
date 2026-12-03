"""Separate raw and scorable evidence with ties, fixed controls and mature returns."""

from pathlib import Path

import numpy as np
import pandas as pd

from core.round27.io import write_json
from core.round28 import train as factory
from core.round28.analysis import partial_daily, spearman
from core.round28.contract import HEADS, STAGES
from core.round28.factors import KEYS
from core.round28_1.diagnostics import tie_quintile
from core.stock_readonly import sha256_file

from .contract import CONFIG, CONTROLS, FEATURES, MAIN

S0 = "ROUND7_FLAT_5BP"


def score_conditional(block, feature, outcome, controls):
    columns = [feature, outcome, *controls]
    available = block[columns].dropna()
    if len(available) < max(8, 5 + len(controls)):
        return np.nan, len(available), "INSUFFICIENT_CONTROL_ROWS"
    value = partial_daily(available, feature, outcome, list(controls))
    return value, len(available), "OK" if np.isfinite(value) else "CONSTANT_OR_COLLINEAR_RESIDUAL"


def missing_bin(values, field):
    numeric = values[field].dropna()
    return numeric.nunique(), int(numeric.duplicated(keep=False).sum()), int(numeric.eq(0).sum())


def evidence(project, root, old):
    output = root / "factors"
    price_path = project / "result/round28_1/private/candidate_price_segments.parquet"
    legs = None
    if price_path.exists():
        cols = KEYS + ["pre_buy_log", "buy_day_log", "day2_log", "post_buy_fixed_log"]
        legs = pd.read_parquet(price_path, columns=cols)
    daily_rows, shapes, missing, horizons, reps = [], [], [], [], []
    for name, head in HEADS.items():
        frame = pd.read_parquet(root / "private" / f"{name}_diagnostics.parquet")
        base = pd.read_parquet(root / "private/scopes" / f"{name}_base.parquet").rename(
            columns={"signal_date": "trade_date", "score": "base_oof"})
        frame = frame.merge(base, on=KEYS, how="left", validate="one_to_one")
        for phase, (start, end) in STAGES.items():
            window = frame.loc[frame["trade_date"].between(start, end)].copy()
            window.loc[window[head.label_end_column].gt(end), head.target] = np.nan
            for factor, feature in FEATURES.items():
                controls = (*CONTROLS[factor], "base_oof")
                if legs is not None and factor == "G3":
                    merged = window.merge(legs, on=KEYS, how="left", validate="one_to_one")
                    buckets = merged.groupby(merged["trade_date"].dt.strftime("%Y-%m" if start.startswith("2026") else "%Y"))
                    for period, block in buckets:
                        for response in ("pre_buy_log", "buy_day_log", "day2_log", "post_buy_fixed_log"):
                            ic = block.groupby("trade_date").apply(lambda group: spearman(group[feature], group[response]), include_groups=False)
                            horizons.append({"stage": phase, "head": name, "period": period, "leg": response,
                                             "valid_days": int(ic.notna().sum()), "rank_ic": ic.mean()})
                for pool, data in [("RAW_CANDIDATE", window), ("FORMAL_MASK", window.loc[window["base_oof"].notna()])]:
                    for day, block in data.groupby("trade_date", sort=True):
                        p = {"stage": phase, "head": name, "factor": factor, "pool": pool, "trade_date": day}
                        raw = spearman(block[feature], block[head.target])
                        ctrl, pairs, status = score_conditional(block, feature, head.target, controls)
                        unique, same, zero = missing_bin(block, feature)
                        finite = block[feature].notna()
                        labeled = block[head.target].notna()
                        both = block.loc[finite & labeled]
                        values = block.loc[finite, feature]
                        daily_rows.append({**p, "rows": len(block), "valid_factor": int(finite.sum()), "valid_realized_labels": int(labeled.sum()),
                                           "raw_pairs": len(both), "unique_values": unique, "tie_rows": same, "zeros": zero,
                                           "q01": values.quantile(.01), "q50": values.median(), "q99": values.quantile(.99),
                                           "factor_mean": values.mean(), "raw_ic": raw, "conditional_ic": ctrl,
                                           "conditional_pairs": pairs, "conditional_status": status})
                        for reason, count in block[f"{factor}_status"].value_counts(dropna=False).items():
                            missing.append({**p, "reason": reason, "rows": int(count)})
                        if len(both) < 5:
                            continue
                        q = tie_quintile(both[feature], CONFIG["directions"][factor])
                        for bucket, grp in both.assign(bucket=q).groupby("bucket"):
                            shapes.append({**p, "bin": int(bucket), "rows": len(grp), "mean_label": grp[head.target].mean()})
                        aligned = both[feature] * CONFIG["directions"][factor]
                        threshold = aligned.nlargest(2).min()
                        finite_lag = both.loc[aligned.ge(threshold)]
                        shapes.append({**p, "bin": "TOP2_TIE_INCLUSIVE", "rows": len(finite_lag),
                                       "mean_label": finite_lag[head.target].mean()})
    daily = pd.DataFrame(daily_rows)
    daily.to_csv(output / "diagnostic_daily.csv", index=False)
    shapes = pd.DataFrame(shapes)
    miss = pd.DataFrame(missing)
    keys = ["stage", "head", "factor", "pool"]
    agg = {"rows": ("rows", "sum"), "observed": ("valid_factor", "sum"), "raw_pairs": ("raw_pairs", "sum"),
           "conditional_pairs": ("conditional_pairs", "sum"), "raw_ic": ("raw_ic", "mean"),
           "conditional_ic": ("conditional_ic", "mean"), "raw_days": ("raw_ic", "count"),
           "conditional_days": ("conditional_ic", "count"), "ic_daily_sd": ("raw_ic", "std"),
           "avg_daily_unique": ("unique_values", "mean"), "zero_rows": ("zeros", "sum"), "tie_rows": ("tie_rows", "sum"),
           "mean_daily_q01": ("q01", "mean"), "mean_daily_q50": ("q50", "mean"), "mean_daily_q99": ("q99", "mean")}
    for granularity in ("stage", "year", "month"):
        cols = keys.copy()
        if granularity != "stage":
            cols.append("period")
            for f in (daily, shapes, miss):
                f["period"] = f["trade_date"].dt.strftime("%Y" if granularity == "year" else "%Y-%m")
        details = daily.groupby(cols).agg(**agg).reset_index()
        details["factor_coverage"] = details["observed"] / details["rows"]
        details["zero_share"] = details["zero_rows"] / details["observed"]
        details["tie_share"] = details["tie_rows"] / details["observed"]
        details["icir"] = details["raw_ic"] / details["ic_daily_sd"].replace(0, np.nan)
        details["conditional_inference_status"] = np.where(details["conditional_days"].ge(60), "ESTIMATED", "SMALL_SAMPLE")
        details.to_csv(output / ("diagnostic_evidence.csv" if granularity == "stage" else f"diagnostic_evidence_{granularity}.csv"), index=False)
        by_shape = shapes.groupby(cols + ["bin"]).agg(rows=("rows", "sum"), dates=("trade_date", "size"),
                                                       mean_equal_day_label=("mean_label", "mean")).reset_index()
        by_shape.to_csv(output / f"quintiles_{granularity}.csv", index=False)
        miss.groupby(cols + ["reason"], dropna=False)["rows"].sum().to_csv(output / f"missing_{granularity}.csv")
    pd.DataFrame(horizons).to_csv(output / "G3_pre_after_buy_ic.csv", index=False)
    redundancy(project, root, old)
    coverage_by_fills(root)
    write_json(root / "audit/diagnostics.json", {
        "status": "COMPLETE", "price_legs_source_sha256": sha256_file(price_path) if legs is not None else None,
        "price_legs_status": "VERIFIED_ROUND28_1_ADJUSTED_PRICE_LEGS" if legs is not None else "MISSING_PRIOR_DIAGNOSTIC_CACHE",
        "same_phase_label_maturity_cutoff": True, "conditional": "intraday cross-section, rank residuals; missing controls stay missing",
        "tie_group": "average ranks with exact ties unsplit in quintiles, inclusive at Top2 boundary",
    })


def redundancy(project, root, old):
    # Five/Ten replacement uses the real fold input. Repeat that exact
    # maturity and legacy mask for additional OOF and prior-factor comparisons.
    from core.round28.data import load_candidate_inputs

    bundle = load_candidate_inputs(project / "result/round27/prepared")
    f = pd.read_parquet(root / "factors/factor_panel.parquet")
    prior_path = old / "factors/factor_panel.parquet"
    prior_cols = ["pre_event_cto20", "t1_profit_supply", "overhead_cost_mass"]
    legacy = pd.read_parquet(prior_path, columns=KEYS + prior_cols)
    zoo_path = project / "result/round21_2/data/factor_panel.parquet"
    zoo_tests = ["r21_j2_preboard_px_vwap20", "r21_j3_preboard_high_prox", "r21_j4_prior_ret_per_turnover"]
    if zoo_path.exists():
        zoo = pd.read_parquet(zoo_path, columns=KEYS + zoo_tests)
        zoo["trade_date"] = pd.to_datetime(zoo["trade_date"])
        legacy = legacy.merge(zoo, on=KEYS, how="left", validate="one_to_one")
        prior_cols += zoo_tests
    results = []
    for name, contract in HEADS.items():
        fitted = bundle[name][0].merge(f, on=KEYS, how="left", validate="one_to_one")
        base = pd.read_parquet(root / "private/scopes" / f"{name}_base.parquet").rename(
            columns={"signal_date": "trade_date", "score": "original_head_oof"})
        fitted = fitted.merge(base, on=KEYS, how="left", validate="one_to_one")
        fitted = fitted.merge(legacy, on=KEYS, how="left", validate="one_to_one")
        fitted = fitted.replace([np.inf, -np.inf], np.nan).dropna(subset=[*contract.features, contract.target])
        for year in factory.YEARS:
            mask = factory.maturity(fitted, year, contract.label_end_column)
            band = fitted.loc[mask]
            valid_dates = band.groupby("trade_date")["instrument_id"].transform("size").ge(2)
            band = band.loc[valid_dates]
            assert band.empty or band[contract.label_end_column].max().year < year
            for factor, feature in FEATURES.items():
                compare = ["original_head_oof", *prior_cols, *CONTROLS[factor]]
                for ctrl in compare:
                    p = band[[feature, ctrl]].dropna()
                    results.append({"head": name, "forecast_year": year, "factor": factor, "comparison": ctrl,
                                    "train_rows": len(band), "pairs": len(p), "spearman": spearman(p[feature], p[ctrl])})
    pd.DataFrame(results).to_csv(root / "factors/old_scores_controls_library_correlations.csv", index=False)


def coverage_by_fills(root):
    factor = pd.read_parquet(root / "factors/factor_panel.parquet")
    table = []
    for stage in STAGES:
        target = root / stage / "books"
        for fee in sorted(p.name for p in target.iterdir()):
            for code in list(MAIN)[1:]:
                feature = FEATURES[code.split("_")[1]]
                path = target / fee / code
                inc = pd.read_parquet(path / "orders.parquet")
                trades = pd.read_parquet(path / "trades.parquet")
                inc = inc.loc[inc["side"].eq("buy")].merge(
                    factor[KEYS + [feature]].rename(columns={"trade_date": "signal_date"}),
                    on=["signal_date", "instrument_id"], how="left", validate="one_to_one")
                inc = inc.merge(trades[["signal_date", "instrument_id", "net_pnl"]], on=["signal_date", "instrument_id"],
                                how="left", validate="one_to_one")
                for covered, block in inc.groupby(inc[feature].notna()):
                    table.append({"stage": stage, "fee": fee, "experiment": code, "factor_available": covered,
                                  "planned": len(block), "filled": int(block["status"].eq("FILLED").sum()),
                                  "closed": int(block["net_pnl"].notna().sum()), "net_closed_pnl_cny": block["net_pnl"].sum()})
    pd.DataFrame(table).to_csv(root / "factors/account_factor_coverage.csv", index=False)
