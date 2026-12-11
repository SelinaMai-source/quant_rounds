"""Evaluate the factor archive in Five, Ten, and both R7 heads."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

import numpy as np
import pandas as pd

from coalpha.fitness import moving_block_ci
from coalpha.state import freeze
from core.round27.io import write_json, write_parquet, write_text
from core.round30_r7_v1 import accounts as native
from core.round30_r7_v1.baseline import KEYS, SIG, apply_state, fit_panel, fuse, read
from core.round30_r7_v1.contract import COSTS, S0, digest
from core.round34_r7_v1 import accounts, dual_head_correlation as corr, factor_v1_study
from core.round34_r7_v1.baseline import E0
from core.round34_r7_v1.core_factors import HEADS
from core.round34_r7_v1.dual_head_inputs import factor_history
from core.stock_readonly import sha256_file

SELECTION = ("2018-01-01", "2025-12-31")
TEST = ("2026-01-01", "2026-11-30")
PLACEMENTS = {"five": ("five",), "ten": ("ten",), "both": ("five", "ten")}
FINALISTS_PER_PLACEMENT = 5
HEAD_BY_NAME = {head.name: head for head in HEADS}
_fit_values = None


def admission(root, receipts, samples):
    accepted, diagnostics = [], []
    for row in receipts:
        key = row["factor_id"]
        field = corr.factor_column(key)
        info = dict(row)
        if row["status"] == "READY":
            info["coverage_by_head"] = {head: float(sample[field].notna().mean()) for head, sample in samples.items()}
            if any(sample[field].nunique() < 2 or info["coverage_by_head"][head] < .70
                   for head, sample in samples.items()):
                info["status"] = "INSUFFICIENT_R7_COVERAGE"
            else:
                prior = next((other for other in accepted if any(
                    all(np.allclose(sample[field], sign * sample[corr.factor_column(other)],
                                    equal_nan=True, rtol=1e-8, atol=1e-10) for sample in samples.values())
                    for sign in (1, -1))), None)
                if prior is not None:
                    info |= {"status": "EQUIVALENT_R7_VALUES", "alias_of": prior}
                else:
                    accepted.append(key)
        diagnostics.append(info)
    freeze(root / "factor_admission.json", diagnostics)
    return accepted


def fold_adjustments(root, groups, values):
    fields = sorted({corr.factor_column(key) for group in groups for key in group})
    training = {head.name: pd.read_parquet(root / f"data/{head.name}_train.parquet",
                                          filters=[("trade_date", "<=", pd.Timestamp(SELECTION[1]))])
                .join(values, on=KEYS, validate="one_to_one") for head in HEADS}
    layouts = {"adjusted": {}, "sensitivity": {}}
    evidence = {"adjusted": [], "sensitivity": []}
    maxima = []
    for head in HEADS:
        for year in range(2018, 2027):
            frame = fit_panel(head, training[head.name], year)
            overlaps, strongest = corr.replacement_candidates(frame, head, fields, minimum=corr.SENSITIVITY_LIMIT)
            strict = {old: {key: stat for key, stat in candidates.items()
                            if stat["median_abs_annual_rho"] >= corr.REPLACEMENT_LIMIT}
                      for old, candidates in overlaps.items()}
            latest = str(frame[head.label_end_column].max().date())
            maxima.append({"head": head.name, "year": year, "latest_label": latest, "strongest_pair": strongest,
                           "eligible_pairs": sum(len(candidates) for candidates in strict.values())})
            for mode, edges in (("adjusted", strict), ("sensitivity", overlaps)):
                if not any(edges.values()):
                    continue
                for group in groups:
                    proposed, decisions = corr.adjusted_fields(frame, head, [corr.factor_column(k) for k in group], edges)
                    if decisions:
                        evidence[mode].append({"head": head.name, "year": year, "factors": list(group),
                                               "retained": proposed, "decisions": decisions, "latest_label": latest})
                    if proposed != list(head.features):
                        layouts[mode][(head.name, year, group)] = proposed
    freeze(root / "core_adjustments.json", evidence["adjusted"])
    freeze(root / "core_sensitivity.json", evidence["sensitivity"])
    freeze(root / "fold_redundancy.json", maxima)
    return layouts


def build_design(groups, adjustments, sensitivity=None):
    result = {}
    for group in groups:
        identity = digest(group)[:16]
        for placement, heads in PLACEMENTS.items():
            modes = ["full"]
            keys = [(head, year, group) for head in heads for year in range(2018, 2026)]
            if any(key in adjustments for key in keys):
                modes.append("adjusted")
            if sensitivity and any(sensitivity.get(key) != adjustments.get(key) for key in keys) and any(
                key in sensitivity for key in keys
            ):
                modes.append("sensitivity")
            for mode in modes:
                code = f"R34_DUAL_{placement.upper()}_{mode.upper()}_{identity}"
                result[code] = {"factors": list(group), "placement": placement, "mode": mode}
    return result


def _fit_fold(repo, root, task):
    head, year, features, factors = task
    identity = digest(task)[:24]
    folders = root / "head_predictions" / head / str(year)
    output = folders / f"{identity}.parquet"
    receipt = output.with_suffix(".json")
    if output.is_file() and receipt.is_file():
        memo = read(receipt)
        if sha256_file(output) == memo["scores_sha256"] and all(
            sha256_file(root / model["relative_path"]) == model["model_sha256"] for model in memo["models"]
        ):
            return task, output, memo["model_identity"]
    extras = {corr.factor_column(key): _fit_values[key].rename(corr.factor_column(key)) for key in factors}
    preds, model_rows = accounts.refit_head(repo, root, HEAD_BY_NAME[head], features, extras, identity, year, year,
                                           evaluation_labels=False)
    for model in model_rows:
        seed = model["seed"]
        model["relative_path"] = (f"private/r34_models/{head}/{identity}/{year}/{seed}/"
                                  f"models/xgbranker_{year-3}_{year-1}_to_{year}.json")
    write_parquet(output, preds)
    model_id = digest(model_rows)
    write_json(receipt, {"scores_sha256": sha256_file(output), "models": model_rows, "model_identity": model_id})
    return task, output, model_id


def _fold_map(design, years, adjustments):
    layouts = {}
    for code, trial in design.items():
        factors = tuple(trial["factors"])
        adjusted = adjustments.get(trial["mode"], {})
        matches = {}
        for head in PLACEMENTS[trial["placement"]]:
            fields = HEAD_BY_NAME[head].features
            matches[head] = tuple(
                (head, year, tuple(adjusted.get((head, year, factors), fields)), factors) for year in years
            )
        layouts[code] = matches
    return layouts


def _plans(repo, root, design, adjustments, values, bounds, workers, stage):
    global _fit_values
    first, last = (pd.Timestamp(day).year for day in bounds)
    years = range(first, last + 1)
    folds = _fold_map(design, years, adjustments)
    tasks = sorted({task for used in folds.values() for jobs in used.values() for task in jobs})
    fitted = {}
    _fit_values = values
    runner = partial(_fit_fold, repo, root)
    print(f"{stage}: {len(design)} recipes, {len(tasks)} unique head-year fits", flush=True)
    try:
        with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
            for i, (task, path, model_id) in enumerate(pool.map(runner, tasks), 1):
                fitted[task] = (path, model_id)
                if i % 50 == 0 or i == len(tasks):
                    print(f"{stage} head-year fits {i}/{len(tasks)}", flush=True)
    finally:
        _fit_values = None

    filters = [("signal_date", ">=", pd.Timestamp(bounds[0])), ("signal_date", "<=", pd.Timestamp(bounds[1]))]
    base = root / "private/strategies" / E0
    risk = pd.read_parquet(base / "daily_risk.parquet", filters=filters)
    gaps = pd.read_parquet(root / "data/risk_panel.parquet", columns=[*SIG, "d1_open_gap"], filters=filters)
    original = {head.name: pd.read_parquet(root / f"private/scopes/{head.name}_base.parquet", filters=filters)
                for head in HEADS}
    identity = read(root / "audit/baseline_signal_manifest.json")
    result = {E0: (pd.read_parquet(base / "signals.parquet", filters=filters), identity)}
    cache = {}
    for code, layout in folds.items():
        scores = dict(original)
        ids = {}
        for head, jobs in layout.items():
            if jobs not in cache:
                cache[jobs] = pd.concat([pd.read_parquet(fitted[task][0]) for task in jobs], ignore_index=True)
            scores[head] = cache[jobs]
            ids[head] = [fitted[task][1] for task in jobs]
        plan = apply_state(fuse(scores["five"], scores["ten"], gaps), risk)
        result[code] = (plan, identity | {"model_identity": digest([identity["model_identity"], ids]), "trial": design[code]})
    return result


def _metrics(root, stage, design, fees):
    output = []
    for fee in fees:
        parent = root / stage / "books" / fee
        control = read(parent / E0 / "summary.json")
        baseline_nav = pd.read_parquet(parent / E0 / "nav.parquet", columns=["trade_date", "daily_return"])
        for code, trial in design.items():
            book = parent / code
            metrics = read(book / "summary.json")
            nav = pd.read_parquet(book / "nav.parquet", columns=["trade_date", "daily_return"])
            pd.testing.assert_series_equal(nav.trade_date, baseline_nav.trade_date, check_exact=True)
            returns = nav.daily_return - baseline_nav.daily_return
            interval = moving_block_ci(returns, size=20, draws=2000, seed=34)
            year_delta = ((1 + nav.daily_return).groupby(nav.trade_date.dt.year).prod()
                          - (1 + baseline_nav.daily_return).groupby(nav.trade_date.dt.year).prod())
            output.append({"variant": code, **trial, "stage": stage, "fee": fee,
                           "terminal_nav": metrics["terminal_nav"], "e0_nav": control["terminal_nav"],
                           "delta_vs_e0": metrics["terminal_nav"] - control["terminal_nav"],
                           "max_drawdown": metrics["max_dd"], "e0_drawdown": control["max_dd"],
                           "sharpe": metrics["sharpe"], "trades": metrics["completed_trades"],
                           "yearly_excess_return": {str(y): float(v) for y, v in year_delta.items()},
                           "mean_daily_excess_ci95": interval})
    write_json(root / f"{stage}.json", output)
    return output


def backtest(repo, root, stage, bounds, design, adjustments, values, workers, resume, fees):
    plans = _plans(repo, root, design, adjustments, values, bounds, workers, stage)
    current_stages = native.STAGES
    native.STAGES = current_stages | {stage: bounds}
    try:
        accounts.run_stage(root, stage, plans, workers, resume, fees)
    finally:
        native.STAGES = current_stages
    return _metrics(root, stage, design, fees)


def shortlist(selection, design):
    chosen = {}
    for place in PLACEMENTS:
        candidates = [row for row in selection if row["placement"] == place
                      and row["delta_vs_e0"] > 0 and sum(x > 0 for x in row["yearly_excess_return"].values()) >= 5]
        order = sorted(candidates, key=lambda row: (-row["delta_vs_e0"], len(row["factors"]), row["variant"]))
        chosen.update({row["variant"]: design[row["variant"]] for row in order[:FINALISTS_PER_PLACEMENT]})
    return chosen


def test_cases(design, finalists):
    roles = {code: "SINGLE_DIAGNOSTIC" for code, row in design.items()
             if len(row["factors"]) == 1}
    for code in finalists:
        if design[code]["mode"] != "full":
            match = code.replace(f"_{design[code]['mode'].upper()}_", "_FULL_")
            roles.setdefault(match, "MATCHED_FULL")
        roles[code] = "FINALIST"
    return {code: design[code] | {"test_role": role} for code, role in roles.items()}


def compare_placements(report, selection, test):
    results = pd.DataFrame([*selection, *(test or [])])
    results["factor_group"] = results.factors.map(" + ".join)
    index = ["stage", "fee", "factor_group"]
    full = results.loc[results["mode"].eq("full")]
    across = full.pivot(index=index, columns="placement", values="delta_vs_e0").reset_index()
    for head in PLACEMENTS:
        across = across.rename(columns={head: f"{head}_delta_vs_e0"})
    write_text(report / "placement_comparison.csv", across.to_csv(index=False))
    key = [*index, "placement"]
    adjusted_rows = results.loc[~results["mode"].eq("full"), [*key, "variant", "mode", "delta_vs_e0"]]
    adjustment = adjusted_rows.merge(full[[*key, "delta_vs_e0"]], on=key, validate="many_to_one",
                                     suffixes=("", "_full"), how="left")
    adjustment["delta_vs_same_group_full"] = adjustment.delta_vs_e0 - adjustment.delta_vs_e0_full
    write_text(report / "adjustment_comparison.csv", adjustment.to_csv(index=False))


def publish(root, selection, finalists, test=None):
    report = root / "report"
    write_text(report / "selection.csv", pd.DataFrame(selection).to_csv(index=False))
    if test is not None and test:
        write_text(report / "test.csv", pd.DataFrame(test).to_csv(index=False))
    compare_placements(report, selection, test)
    factors = Counter(row["status"] for row in read(root / "factor_admission.json"))
    groups = Counter(len(group) for group in {tuple(row["factors"]) for row in selection})
    outcomes = {}
    if test is not None:
        for key in finalists:
            rows = [row for row in test if row["variant"] == key]
            base = next(row for row in rows if row["fee"] == S0)
            pos = len(rows) == len(COSTS) and all(row["delta_vs_e0"] > 0 for row in rows)
            lower = base["mean_daily_excess_ci95"]
            outcomes[key] = ("POSITIVE_ALL_FEES_CI_ABOVE_ZERO" if pos and lower and lower[0] > 0
                             else "POSITIVE_UNCERTAIN" if pos else "FAILED_FEE_CHECK")
    summary = {"status": "COMPLETE" if test is not None else "TEST_PENDING", "admission": factors,
               "groups_by_size": {str(k): v for k, v in sorted(groups.items())},
               "selection_trials": len(selection), "finalists": len(finalists), "test_accounts": len(test or []),
               "test_decisions": outcomes}
    write_json(report / "summary.json", summary)
    lines = ["# Round34 因子_v1 双头试验", "",
             "2018–2025 年筛选，2026-01-01 至 2026-11-30 检验，每期独立以 30 万元开账。",
             "使用冻结的 R7 执行、90/10 融合、每日风险倍率与年度滚动五种子。原始 R7 为对照。", "",
             f"实跑 {len(selection)} 个筛选配置。单因子、双因子和三因子分别有 "
             f"{groups[1]}、{groups[2]}、{groups[3]} 个组。每组覆盖 Five、Ten 及双头。",
             "每组均保留原字段做比较。另按 0.75 和 0.60 两档相关性门槛审计原字段，仅单列历史训练窗中实际调整的配置。", "",
             "| 放置位置 | 筛选配置 | 正增量 | 冻结入围 | 2026 原费率领先 |", "|---|---:|---:|---:|---:|"]
    for place in PLACEMENTS:
        rows = [row for row in selection if row["placement"] == place]
        passed = sum(row["delta_vs_e0"] > 0 for row in rows)
        count = sum(trial["placement"] == place for trial in finalists.values())
        wins = sum(row["variant"] in finalists and row["placement"] == place and row["fee"] == S0
                   and row["delta_vs_e0"] > 0 for row in test or [])
        test_wins = str(wins) if test is not None else "待执行"
        lines.append(f"| {place} | {len(rows)} | {passed} | {count} | {test_wins} |")
    lines += ["", "检验期额外保留所有单因子试验和入围调整方案的原字段对照作为诊断。",
              "年度核心字段调整仅依据预测年以前的训练窗和已成熟标签。"
              "相关性与组合网格用整个筛选期冻结，因此筛选结果用于选型。2026 年的这段历史在早前 Round34 有其他试验。", "",
              "[筛选结果](selection.csv) · [相关性](../correlations.json) · [字段调整](../core_sensitivity.json)"
              " · [组合矩阵](../matrix_expanded.json) · [因子准入](../factor_admission.json)"]
    lines[-1] += " · [头间对照](placement_comparison.csv) · [调整字段对照](adjustment_comparison.csv)"
    if test:
        lines[-1] += " · [2026 检验结果](test.csv)"
    write_text(report / "REPORT.md", "\n".join(lines) + "\n")


def run(repo, root, framework, framework_sha, workers, resume):
    rows, sha = factor_v1_study.archive(framework)
    freeze(root / "manifest.json", {"archive_commit": factor_v1_study.ARCHIVE, "archive_sha256": sha,
                                    "framework_commit": framework_sha, "selection": SELECTION, "test": TEST,
                                    "group_size_max": corr.MAX_GROUP_SIZE, "combination_rho_max": corr.COMBINATION_LIMIT,
                                    "replacement_rho_min": corr.REPLACEMENT_LIMIT,
                                    "core_conditional_ic_margin": corr.CONDITIONAL_MARGIN,
                                    "selection_fee": S0, "finalists_per_placement": FINALISTS_PER_PLACEMENT})
    evidence, values = factor_history(root, framework, rows, "selection", SELECTION[1], workers, check=True)
    columns = values.rename(columns=corr.factor_column)
    samples = {head.name: corr.candidate_sample(root, head, SELECTION, columns) for head in HEADS}
    allowed = admission(root, evidence, samples)
    groups, correlations = corr.screen_groups(samples, {head.name: head.features for head in HEADS}, allowed)
    freeze(root / "correlations.json", correlations)
    freeze(root / "sensitivity_protocol.json", {"replacement_rho_min": corr.SENSITIVITY_LIMIT,
                                                "selection": SELECTION, "joint_conditional_screen": True})
    adjust = fold_adjustments(root, groups, columns)
    freeze(root / "matrix.json", build_design(groups, adjust["adjusted"]))
    design = build_design(groups, adjust["adjusted"], adjust["sensitivity"])
    freeze(root / "matrix_expanded.json", design)
    if not design:
        raise ValueError("No archive factor passed the dual-head admission checks")
    print(f"Admitted {len(allowed)} factors in {len(groups)} groups, {len(design)} strategy recipes", flush=True)
    selection = backtest(repo, root, "selection", SELECTION, design, adjust, values, workers, resume, (S0,))
    finalists = shortlist(selection, design)
    freeze(root / "finalists.json", {"recipes": finalists, "rule": "positive terminal and >=5 positive years, top five per placement"})
    checks = test_cases(design, finalists)
    freeze(root / "test_cases.json", checks)
    publish(root, selection, finalists, None)
    test = []
    if checks:
        keys = {key for trial in checks.values() for key in trial["factors"]}
        finalists_sources = [row for row in rows if row["factor_id"] in keys]
        audit, updated = factor_history(root, framework, finalists_sources, "test", TEST[1], workers, check=False)
        if any(row["status"] != "READY" for row in audit):
            raise ValueError("A selected archive factor failed in the untouched test data computation")
        factor_v1_study.verify_value_prefix(values, updated)
        test = backtest(repo, root, "test", TEST, checks, adjust, updated, workers, resume, tuple(COSTS))
    publish(root, selection, finalists, test)
