"""Factor evidence, paired account inference, realized attribution and reporting."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from core.round27.io import write_json, write_text
from core.stock_readonly import sha256_file

from .contract import BOOT, COSTS, E0, FEATURES, HEADS, INITIAL, MAIN, REPO, STAGES
from .factors import KEYS

S0 = next(iter(COSTS))
NEIGHBORS = ["r21_j2_preboard_px_vwap20", "r21_j3_preboard_high_prox", "r21_j4_prior_ret_per_turnover"]
PREDECESSOR = {
    "F1": "Average overnight returns ending D−1. Distinct from g1_ret_5 total return and D+1 d1_open_gap.",
    "F2": "Turnover × price discount; equivalent to that interaction by algebra, distinct from either term alone.",
    "F3": "252-session decayed band mass. J2 is mean VWAP displacement, J3 distance from past high, and J4 prior return per turnover.",
}


def spearman(a, b, minimum=5):
    pairs = pd.concat([a, b], axis=1).dropna()
    if len(pairs) < minimum or pairs.iloc[:, 0].nunique() < 2 or pairs.iloc[:, 1].nunique() < 2:
        return np.nan
    return pairs.iloc[:, 0].corr(pairs.iloc[:, 1], method="spearman")


def partial_daily(block, score, outcome, controls):
    clean = block[[score, outcome, *controls]].dropna().rank()
    if len(clean) < max(8, len(controls) + 5):
        return np.nan
    x = np.column_stack([np.ones(len(clean)), clean[controls].to_numpy()])
    y = clean[[score, outcome]].to_numpy()
    residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    if np.any(residual.std(axis=0) < 1e-8):
        return np.nan
    return float(np.corrcoef(residual.T)[0, 1])


def factor_evidence(project, root):
    folder = root / "factors"
    existing = project / "result/round21_2/data/factor_panel.parquet"
    reference = pd.read_parquet(existing, columns=KEYS + NEIGHBORS) if existing.exists() else None
    if reference is not None:
        reference["trade_date"] = pd.to_datetime(reference["trade_date"])
    controls = {
        "F1": ["g1_ret_5", "d1_open_gap"],
        "F2": ["turnover_raw", "fb_close_seal_streak_norm", "g0_amt_vs_5"],
        "F3": ["g1_ret_5", "h8_pullback_from_20d_high"],
    }
    metrics, shape, around, daily_frames = [], [], [], []
    for name, head in HEADS.items():
        source = pd.read_parquet(root / "private" / f"{name}_diagnostics.parquet")
        source["year"] = source["trade_date"].dt.year
        if reference is not None:
            source = source.merge(reference, on=KEYS, how="left", validate="one_to_one")
        for phase, dates in STAGES.items():
            period = source.loc[source["trade_date"].between(*dates)].copy()
            period.loc[period[head.label_end_column].gt(dates[1]), head.target] = np.nan
            for factor, feature in FEATURES.items():
                outcome = head.target
                grouped = period.groupby("trade_date", sort=True)
                days = []
                for day, block in grouped:
                    pairs = block[[feature, outcome]].dropna()
                    ic = spearman(block[feature], block[outcome])
                    conditional = partial_daily(block, feature, outcome, controls[factor])
                    days.append({"trade_date": day, "ic": ic, "conditional_ic": conditional, "pairs": len(pairs)})
                    if len(pairs) >= 5 and pairs[feature].nunique() > 1:
                        direction = 1 if factor == "F1" else -1
                        ordered = pairs.sort_values(feature, ascending=direction > 0, kind="stable")
                        tiles = np.minimum(np.arange(len(ordered)) * 5 // len(ordered) + 1, 5)
                        for quantile, returns in ordered[outcome].groupby(tiles):
                            shape.append({"phase": phase, "head": name, "factor": factor,
                                          "trade_date": day, "quantile": int(quantile), "returns": float(returns.mean()),
                                          "observations": len(returns)})
                        best = ordered[outcome].iloc[-min(2, len(ordered)):]
                        shape.append({"phase": phase, "head": name, "factor": factor, "trade_date": day,
                                      "quantile": "TOP2_HYPOTHESIS", "returns": float(best.mean()), "observations": len(best)})
                daily = pd.DataFrame(days)
                for win in (60, 120, 252):
                    daily[f"ROUND21_INTERNAL_W{win}"] = daily["ic"].rolling(win, min_periods=int(win * .5)).mean()
                daily_frames.append(daily.assign(phase=phase, head=name, factor=factor, outcome=outcome))
                ic_series = daily["ic"].dropna()
                cond_series = daily["conditional_ic"].dropna()
                metrics.append({"phase": phase, "head": name, "factor": factor, "label": outcome,
                                "universe": "candidate_panel", "candidate_rows": len(period),
                                "coverage": float(period[feature].notna().mean()),
                                "pairs": int(daily["pairs"].sum()), "estimated_ic_days": len(ic_series),
                                "raw_ic": float(ic_series.mean()),
                                "icir": float(ic_series.mean() / ic_series.std(ddof=1)) if ic_series.std(ddof=1) > 0 else np.nan,
                                "conditional_ic": float(cond_series.mean()), "conditional_days": len(cond_series),
                                "status": "ESTIMATED" if len(ic_series) >= 60 else "NOT_IDENTIFIABLE"})
                comparison = list(head.features) + ["turnover_raw", "vwap_to_close",
                                                    "h8_pullback_from_20d_high", "h8_amount_zscore", *NEIGHBORS]
                for year, annual in period.groupby("year"):
                    for col in dict.fromkeys(c for c in comparison if c in annual.columns):
                        pairs = annual[[feature, col]].dropna()
                        around.append({"year": year, "head": name, "factor": factor, "control": col,
                                       "pairs": len(pairs), "rho": spearman(annual[feature], annual[col])})
    pd.DataFrame(metrics).to_csv(folder / "factor_evidence.csv", index=False)
    pd.concat(daily_frames, ignore_index=True).to_csv(folder / "factor_ic_daily_rolling.csv", index=False)
    shapes = pd.DataFrame(shape)
    shapes.groupby(["phase", "head", "factor", "quantile"], sort=False).agg(
        returns=("returns", "mean"), days=("trade_date", "nunique"), observations=("observations", "sum")
    ).reset_index().to_csv(folder / "quintile_and_top_tail.csv", index=False)
    pd.DataFrame(around).to_csv(folder / "annual_redundancy.csv", index=False)
    write_json(folder / "formula_equivalence.json", {
        "formulas": PREDECESSOR, "prior_artifact_sha256": sha256_file(existing) if reference is not None else None,
        "legacy_diagnostic_availability": "Round21.2 archived J2/J3/J4 samples; post-archive rows left missing.",
    })


def phase_label_audit(project, root):
    """Keep observations that mature after an account cutoff out of that phase's diagnostics."""
    from first_board_hermes.baseline import daily_relevance, mean_daily_ndcg
    from .data import load_candidate_inputs
    from .train import fill_diagnostic_labels

    output = root / "factors" / "head_oof.csv"
    oof = pd.read_csv(output)
    rows = []
    tables = load_candidate_inputs(project / "result/round27/prepared")
    extension, _ = fill_diagnostic_labels(tables["five"][1], root)
    extension["stage"] = "stage2_2026_0101_1130"
    late_mark = {
        "five": extension["label_reject_reason"].eq("insufficient_horizon"),
        "ten": extension["label_exit_rule_reason"].isin(
            ["no_executable_exit_before_cutoff", "sell_limit_up_hold", "sell_paused_or_zero_volume",
             "sell_one_price_limit_down"]
        ) | extension["trade_date"].eq(STAGES["stage2_2026_0101_1130"][1]),
    }
    for name, head in HEADS.items():
        ext = extension.loc[late_mark[name], ["trade_date", "stage"]].copy()
        rows.append(ext.assign(head=name, label=head.target, status="PENDING"))
        diag = pd.read_parquet(root / "private" / f"{name}_diagnostics.parquet")
        source = diag.loc[diag["trade_date"].dt.year.eq(2025)].copy()
        later = source[head.label_end_column].gt("2025-12-31")
        if later.any():
            prior = source.loc[later, ["trade_date"]].copy()
            rows.append(prior.assign(stage="stage1_2018_2025", head=name, label=head.target, status="PENDING"))
        source.loc[later, head.target] = np.nan
        for idx, row in oof.loc[oof["head"].eq(name) & oof["year"].eq(2025)].iterrows():
            scope = root / "private" / "scopes" / f"{name}_{row['variant']}.parquet"
            result = pd.read_parquet(scope)
            result = result.loc[result["signal_date"].dt.year.eq(2025)].rename(columns={"signal_date": "trade_date"})
            scored = result.merge(source[KEYS + [head.target]], on=KEYS, validate="one_to_one").dropna(subset=[head.target])
            scored["relevance"] = daily_relevance(scored, target=head.target, n_bins=head.rank_n_bins)
            ic = scored.groupby("trade_date").apply(lambda part: spearman(part["score"], part[head.target]), include_groups=False)
            oof.loc[idx, ["labeled_rows", "valid_ic_days", "rank_ic", "ndcg"]] = [
                len(scored), int(ic.notna().sum()), float(ic.mean()),
                mean_daily_ndcg(scored.rename(columns={"trade_date": "signal_date"}), k=int(head.eval_metric[-1]))]
    oof.to_csv(output, index=False)
    pending = pd.concat(rows, ignore_index=True).groupby(["stage", "trade_date", "head", "label", "status"]).size()
    pending.rename("candidate_rows").to_csv(root / "audit" / "pending_labels.csv")


def sample_indices(n):
    rng = np.random.default_rng(BOOT["seed"])
    block = BOOT["block_sessions"]
    draws = BOOT["replications"]
    starts = rng.integers(0, n, size=(draws, int(np.ceil(n / block))))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]


def _metrics_by_resample(returns, index, calendar_years=None):
    sample = returns[index]
    n = sample.shape[1]
    mean = sample.mean(axis=1)
    sharpe = mean * np.sqrt(252) / sample.std(axis=1, ddof=1)
    wealth = np.cumprod(1 + sample, axis=1)
    peak = np.maximum.accumulate(np.maximum(wealth, 1.0), axis=1)
    dd = (wealth / peak - 1).min(axis=1)
    factor = 252 / n if calendar_years is None else 1 / calendar_years
    cagr = wealth[:, -1] ** factor - 1
    ulcer = np.sqrt(np.mean(np.square(wealth / peak - 1), axis=1))
    return np.stack([mean, sharpe, cagr, dd, ulcer, wealth[:, -1] - 1], axis=1)


def _boot_metrics(returns, index, calendar_years=None):
    return np.concatenate([_metrics_by_resample(returns, portion, calendar_years) for portion in np.array_split(index, 25)])


def inference(curves, project, *, main=MAIN, baseline=E0, calendar_years=None):
    candidates = list(main)[1:]
    returns = curves.loc[:, list(main)].pct_change().iloc[1:]
    if returns.isna().any().any():
        raise AssertionError("paired daily series must share the complete phase calendar")
    index = sample_indices(len(returns))
    base = returns[baseline].to_numpy()
    boot_base = _boot_metrics(base, index, calendar_years)
    results = []
    for candidate in candidates:
        sample = _boot_metrics(returns[candidate].to_numpy(), index, calendar_years)
        values = sample - boot_base
        raw = {"experiment": candidate, "replications": len(index), "block": BOOT["block_sessions"],
               "daily_returns": len(base), "method": "paired circular blocks, same indices for every variant"}
        for i, metric in enumerate(("mean", "sharpe", "cagr", "max_dd", "ulcer", "total_return")):
            raw.update({f"delta_{metric}_mean": float(values[:, i].mean()),
                        f"delta_{metric}_p025": float(np.quantile(values[:, i], .025)),
                        f"delta_{metric}_p975": float(np.quantile(values[:, i], .975)),
                        f"delta_{metric}_p05": float(np.quantile(values[:, i], .05)),
                        f"delta_{metric}_p95": float(np.quantile(values[:, i], .95))})
        centered = values[:, 0] - values[:, 0].mean()
        diff = returns[candidate].to_numpy() - base
        observed = diff.mean()
        raw["daily_return_observed"] = float(observed)
        raw["raw_p_one_sided"] = float((1 + (centered >= observed).sum()) / (len(index) + 1))
        results.append(raw)
    # Holm correction across every registered add, separate from the family SPA.
    p = np.array([row["raw_p_one_sided"] for row in results])
    order = p.argsort(kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    for row, pvalue in zip(results, adjusted, strict=True):
        row["holm_p_one_sided"] = pvalue
    try:
        from arch.bootstrap import SPA
    except ImportError:
        isolated = project / "research/round23_6_26_execution/env/lib/python3.13/site-packages"
        if isolated.is_dir():
            sys.path.append(str(isolated))
        from arch.bootstrap import SPA
    test = SPA(-base, -returns[candidates].to_numpy(), block_size=BOOT["block_sessions"],
               reps=BOOT["replications"], bootstrap="circular", seed=BOOT["seed"])
    test.compute()
    spa = {"status": "COMPLETE", "method": "Hansen SPA, studentized, circular blocks, negative net daily return loss",
           "implementation": "arch.bootstrap.SPA", "arch_version": __import__("arch").__version__,
           "observed_statistic": float(np.max(test._studentized_mean())), "alternatives": candidates,
           "n_alternatives": len(candidates), "daily_returns": len(base),
           "p_values": {x: float(y) for x, y in test.pvalues.items()}, **BOOT}
    return pd.DataFrame(results), spa


def _changed(a, b):
    keys = a.index.union(b.index)
    return int(a.reindex(keys).fillna("").ne(b.reindex(keys).fillna("")).sum())


def attribution(base, other):
    def book(folder, name):
        return pd.read_parquet(folder / f"{name}.parquet")
    plans_a, plans_b = (book(p, "plans") for p in (base, other))
    order_a, order_b = (book(p, "orders") for p in (base, other))
    fills_a, fills_b = (row.loc[row["side"].eq("buy") & row["status"].eq("FILLED")] for row in (order_a, order_b))
    trade_a, trade_b = (book(p, "trades") for p in (base, other))
    difference = {}
    for scope, a, b in (("planned", plans_a, plans_b), ("filled", fills_a, fills_b)):
        for rank in (1, 2):
            sides = [frame.loc[frame["selection_rank"].eq(rank)].set_index("signal_date")["instrument_id"]
                     for frame in (a, b)]
            difference[f"top{rank}_{scope}_changes"] = _changed(*sides)
    a, b = (frame.set_index(["signal_date", "instrument_id"]).sort_index()
            for frame in (trade_a, trade_b))
    removed = a.loc[a.index.difference(b.index)]
    added = b.loc[b.index.difference(a.index)]
    same = a.index.intersection(b.index)
    navs = [book(p, "nav")["total_asset"].iloc[-1] for p in (base, other)]
    rejected = [int(row["status"].eq("REJECTED").sum()) for row in (order_a, order_b)]
    cost_a, cost_b = (book(p, "costs") for p in (base, other))
    cost_columns = ["commission", "transfer_fee", "stamp_tax", "slippage_cost"]
    buys_a, buys_b = (frame.loc[frame["side"].eq("buy")] for frame in (cost_a, cost_b))
    pair_keys = ["signal_date", "instrument_id"]
    aligned = buys_a.merge(buys_b, on=pair_keys, suffixes=("_base", "_variant"), validate="one_to_one")
    def eff_bps(frame, suffix):
        return 10_000 * frame[f"slippage_cost{suffix}"] / (frame[f"notional{suffix}"] - frame[f"slippage_cost{suffix}"])
    delta_bps = eff_bps(aligned, "_variant") - eff_bps(aligned, "_base")
    return {**difference, "added_trades": len(added), "removed_trades": len(removed),
            "added_group_net_return": added["ret"].mean(), "removed_group_net_return": removed["ret"].mean(),
            "added_pnl": float(added["net_pnl"].sum()), "removed_pnl": float(removed["net_pnl"].sum()),
            "delta_closed_pnl": float(b["net_pnl"].sum() - a["net_pnl"].sum()), "delta_terminal_wealth": navs[1] - navs[0],
            "common_trade_qty_changes": int(a.loc[same, "initial_quantity"].ne(b.loc[same, "initial_quantity"]).sum()),
            "common_buy_fill_count": len(aligned), "common_buys_with_higher_realized_slippage": int(delta_bps.gt(1e-8).sum()),
            "common_buy_mean_realized_delta_bps": float(delta_bps.mean()),
            "delta_target_budget": float(fills_b["target_name_budget"].sum() - fills_a["target_name_budget"].sum()),
            "delta_allocated_buy_notional": float(fills_b["notional"].sum() - fills_a["notional"].sum()),
            "delta_rejections": rejected[1] - rejected[0],
            "delta_costs": float(cost_b[cost_columns].sum().sum() - cost_a[cost_columns].sum().sum())}


def periods(curves, freq):
    last = curves.groupby(curves.index.to_period(freq)).last()
    result = last / last.shift(fill_value=INITIAL) - 1
    result.index = result.index.astype(str)
    result.index.name = "period"
    if not np.allclose((1 + result).prod(), curves.iloc[-1] / INITIAL):
        raise AssertionError("period returns do not reproduce the books")
    return result


def figures(curves, folder, *, main=MAIN, baseline=E0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = list(main)
    for mode in ("NAV", "Drawdown"):
        fig, ax = plt.subplots(figsize=(11, 5.4), layout="constrained")
        values = curves[columns]
        if mode == "NAV":
            values = values / INITIAL
            ax.set_ylabel("NAV / initial NAV")
        else:
            values = (values / values.cummax() - 1) * 100
            ax.set_ylabel("Drawdown (%)")
        for label in columns:
            ax.plot(values.index, values[label], label=label.removeprefix("R28_"),
                    linewidth=2.3 if label == baseline else 1.05, color="#191919" if label == baseline else None,
                    alpha=1 if label == baseline else .75)
        ax.grid(axis="y", linewidth=.6, alpha=.35)
        ax.legend(loc="best", ncols=2, fontsize=8)
        ax.set_title(f"Round 28 | {folder.name} | {mode}")
        fig.savefig(folder / f"{mode.lower()}.png", dpi=150)
        plt.close(fig)


def analyze_stage(project, root, phase, *, main=MAIN, baseline=E0):
    folder = root / phase
    index = json.loads((folder / "book_index.json").read_text())
    raw = pd.DataFrame([{k: v for k, v in row.items() if k != "books"} for row in index])
    by_book = raw.set_index(["fee", "experiment"], verify_integrity=True)
    realized, stress, curves = [], [], {}
    for row in raw.itertuples(index=False):
        code, fee = row.experiment, row.fee
        book = folder / "books" / fee / code
        base = folder / "books" / fee / baseline
        if fee == S0:
            curves[code] = pd.read_parquet(book / "nav.parquet").set_index("trade_date")["total_asset"]
            if code != baseline:
                realized.append({"experiment": code, **attribution(base, book)})
        else:
            own_baseline_fee = folder / "books" / S0 / code
            stress.append({"experiment": code, "fee": fee, **attribution(own_baseline_fee, book)})
    curve = pd.DataFrame(curves)
    if curve.isna().any().any():
        raise AssertionError("missing NAV on an exchange session")
    curve.to_csv(folder / "daily_nav.csv", float_format="%.10f")
    year, month = periods(curve, "Y"), periods(curve, "M")
    year.to_csv(folder / "yearly_returns.csv")
    month.to_csv(folder / "monthly_returns.csv")
    attribution_table = pd.DataFrame(realized)
    attribution_table.to_csv(folder / "trade_attribution.csv", index=False)
    pd.DataFrame(stress).to_csv(folder / "cost_attribution.csv", index=False)
    figures(curve, folder, main=main, baseline=baseline)
    boot, spa = inference(curve, project, main=main, baseline=baseline)
    boot.to_csv(folder / "paired_bootstrap.csv", index=False)
    write_json(folder / "spa.json", spa)
    freeze = json.loads((root / "audit" / "preregistration.json").read_text())
    gate = freeze.get("economic_gate")
    if gate is None:
        gate = json.loads((root / "audit" / "economic_gate.json").read_text())
    monthly_log = np.log1p(month).sub(np.log1p(month[baseline]), axis=0)
    yearly_log = np.log1p(year).sub(np.log1p(year[baseline]), axis=0)
    concentration = []
    decision_rows = []
    for code in list(curve.columns):
        if code == baseline:
            decision_rows.append({"experiment": code, "decision": "BASELINE"})
            continue
        base, this = (by_book.loc[(S0, key)] for key in (baseline, code))
        fee_deltas = {fee: float(by_book.loc[(fee, code), "terminal_nav"] / by_book.loc[(fee, baseline), "terminal_nav"] - 1)
                      for fee in COSTS}
        changes = attribution_table.set_index("experiment").loc[code]
        outside_years = float(yearly_log.loc[~yearly_log.index.isin(["2024", "2025"]), code].sum()) if phase.startswith("stage1") else None
        flags = {
            "delta_cagr_pass": bool(this.cagr - base.cagr >= gate["delta_cagr_min_abs"]),
            "delta_sharpe_pass": bool(this.sharpe - base.sharpe >= gate["delta_sharpe_min"]),
            "positive_wealth_pass": bool(fee_deltas[S0] >= gate["nav_rel_min"]),
            "actual_fill_identity_pass": bool(changes.top1_filled_changes + changes.top2_filled_changes > 0),
            "max_dd_pass": bool(base.max_dd - this.max_dd <= gate["maxdd_worse_max_abs"]),
            "costs_sign_pass": all(delta > 0 for delta in fee_deltas.values()),
            "outside_2024_2025_pass": bool(outside_years > 0) if outside_years is not None else "NOT_APPLICABLE",
        }
        valid_flags = all(v for v in flags.values() if isinstance(v, bool))
        status = "ECONOMIC_GATE_PASS" if valid_flags else "ECONOMIC_GATE_FAIL"
        if code not in main:
            status = "CONDITIONAL_DIAGNOSTIC"
        decision_rows.append({"experiment": code, "decision": status, **flags,
                              "relative_wealth_delta": fee_deltas[S0], "outside_2024_2025_log_delta": outside_years,
                              **{f"relative_wealth_{name}": value for name, value in fee_deltas.items()}})
        period_excess = monthly_log[code]
        best = period_excess.nlargest(2)
        concentration.append({"experiment": code, "positive_months": int(period_excess.gt(0).sum()),
                              "months": len(period_excess), "largest_positive_months": " / ".join(best.index),
                              "total_log_relative_wealth": float(period_excess.sum()),
                              "excluding_two_best_months_log_delta": float(period_excess.sum() - best.sum()),
                              "positive_years": int(yearly_log[code].gt(0).sum()),
                              "excluding_two_best_years_log_delta": float(yearly_log[code].sum() - yearly_log[code].nlargest(2).sum())
                              if phase.startswith("stage1") else np.nan})
    decision = pd.DataFrame(decision_rows)
    decision.to_csv(folder / "economic_gate.csv", index=False)
    pd.DataFrame(concentration).to_csv(folder / "concentration.csv", index=False)
    raw = raw.merge(decision[["experiment", "decision"]], on="experiment", validate="many_to_one")
    comparisons = ("cagr", "sharpe", "total_return", "max_dd", "terminal_nav", "completed_trades",
                   "win_rate", "mean_trade_net", "average_holding_sessions", "turnover", "average_exposure",
                   "average_cash_ratio", "trading_costs", "rejected_orders", "terminal_positions", "unrealized_pnl",
                   "commission", "transfer_fee", "stamp_tax", "slippage_cost", "buy_fills")
    for metric in comparisons:
        raw[f"delta_{metric}"] = raw[metric] - raw["fee"].map(by_book.loc[(slice(None), baseline), metric].droplevel("experiment"))
    raw["factor"] = raw["experiment"].map(lambda code: code.split("_")[1] if code != baseline else "E0")
    raw["head"] = raw["experiment"].map(lambda code: code.split("_")[2] if code != baseline else "FIVE+TEN")
    raw.to_csv(folder / "cost_scenarios.csv", index=False)
    main_summary = raw.loc[raw["fee"].eq(S0) & raw["experiment"].isin(main)].copy()
    main_summary.to_csv(folder / "summary.csv", index=False)
    conditional = raw.loc[raw["fee"].eq(S0) & ~raw["experiment"].isin(main)].copy()
    report_folds = pd.read_csv(root / "factors" / "training_correlations.csv")
    year_start, year_end = (int(date[:4]) for date in STAGES[phase])
    report_folds = report_folds.loc[report_folds["forecast_year"].between(year_start, year_end)]
    plan = []
    for (head, factor), fold in report_folds.loc[report_folds["nearest"]].groupby(["head", "factor"]):
        tested = int(fold["dropped"].sum())
        for mode in ("REMOVE", "REPLACE"):
            plan.append({"experiment": f"{baseline.split('_')[0]}_{factor}_{head.upper()}_{mode}", "factor": factor, "head": head.upper(),
                         "triggered_folds": tested, "total_folds": len(fold), "max_abs_train_rho": fold["fold_abs_rho"].max(),
                         "status": "TRIGGERED" if tested else "NOT_TRIGGERED",
                         "reason": "" if tested else "No forecast fold met the frozen threshold |rho| >= 0.60."})
    diagnostic = pd.DataFrame(plan)
    if not conditional.empty:
        cols = ["experiment", "cagr", "sharpe", "terminal_nav", "max_dd", "completed_trades",
                "primary_comparator_id", "delta_cagr", "delta_sharpe", "delta_total_return"]
        diagnostic = diagnostic.merge(conditional[cols], on="experiment", how="left", validate="one_to_one")
    diagnostic.to_csv(folder / "conditional_summary.csv", index=False)
    return main_summary, year, month, spa, decision
