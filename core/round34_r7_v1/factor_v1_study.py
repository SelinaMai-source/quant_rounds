"""Evaluate a pinned factor archive against the original and reduced baselines."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from itertools import combinations
from multiprocessing import get_context
import subprocess

import numpy as np
import pandas as pd

from coalpha.data import OHLCV
from coalpha.factor import Factor, Sandbox
from coalpha.state import freeze
from core.round27.io import write_json, write_parquet, write_text
from core.round30_r7_v1 import accounts as native
from core.round30_r7_v1.baseline import KEYS, SIG, apply_state, fuse, read
from core.round30_r7_v1.contract import COSTS, S0, digest
from core.round34_r7_v1 import accounts, baseline, core_combinations, research
from core.round7.contract import TEN_HEAD
from core.stock_readonly import sha256_file

ARCHIVE = "129178fbc586a85f07db7769f44e04dfa2958ea8"
PERIODS = {
    "selection": ("2022-01-01", "2023-12-31"),
    "historical_check": ("2024-01-01", "2025-12-31"),
    "extension": ("2026-01-01", "2026-11-30"),
}
DEVELOPMENT = ("2018-01-01", "2021-12-31")
CORE = core_combinations.CORE
BASES = (baseline.E0, CORE)
MIN_VARIANTS = 100
_bars = _sample = _needed = _fit_values = None


def archive(framework):
    import json

    payload = subprocess.check_output(["git", "-C", str(framework), "show", f"{ARCHIVE}:factors/candidates.json"])
    data = json.loads(payload)
    ids = {row["factor_id"] for row in data["factors"]}
    if len(ids) != data["factor_count"]:
        raise ValueError("Archive identifiers disagree with its manifest")
    for row in data["factors"]:
        if sha256(row["definition"]["code"].encode()).hexdigest() != row["source_sha256"]:
            raise ValueError(f"Archive source mismatch: {row['factor_id']}")
    return data["factors"], sha256(payload).hexdigest()


def market_inputs(root, end, *, market_path=None, heads=("ten",), first=None):
    dates = [("trade_date", "<=", pd.Timestamp(end))]
    bars = pd.read_parquet(market_path or root / "data/market.parquet",
                           columns=KEYS + OHLCV + ["paused"], filters=dates)
    bars = bars.loc[~bars.paused.fillna(True) & np.isfinite(bars[OHLCV]).all(axis=1), KEYS + OHLCV]
    bars = bars.rename(columns={"trade_date": "date"}).sort_values(research.KEYS).reset_index(drop=True)
    if first is not None:
        dates.append(("trade_date", ">=", pd.Timestamp(first)))
    keys = [pd.read_parquet(root / f"data/{head}_{name}.parquet", columns=KEYS, filters=dates)
            for head in heads for name in ("train", "candidates")]
    needed = pd.concat(keys, ignore_index=True).drop_duplicates().rename(columns={"trade_date": "date"})
    return bars, needed


def validation_sample(bars):
    first, last = DEVELOPMENT
    block = bars.loc[bars.date.between(first, last)]
    counts = block.groupby("instrument_id").size().loc[lambda x: x.ge(550)]
    if len(counts) < 24:
        raise ValueError("Insufficient continuous instruments to test factor isolation")
    instruments = sorted(counts.index)
    size = min(32, len(instruments))
    sample_ids = [instruments[i] for i in np.linspace(0, len(instruments) - 1, size, dtype=int)]
    return block.loc[block.instrument_id.isin(sample_ids)].reset_index(drop=True)


def relabel_instruments(frame):
    instruments = sorted(frame.instrument_id.unique())
    return dict(zip(instruments, instruments[::-1], strict=True))


def _local_factor(framework, root, label, check, memory, row):
    key = row["factor_id"]
    evidence = root / "factor_audit" / label / f"{key}.json"
    output = evidence.with_suffix(".parquet")
    if evidence.is_file():
        saved = read(evidence)
        if _audit_values_match(evidence.parent, saved, retry_market=not check):
            return saved
    spec = Factor.from_dict(row["definition"])
    worker = Sandbox(framework, timeout=360, memory_gib=memory)
    info = {"factor_id": key, "fields": list(spec.fields), "source_sha256": row["source_sha256"]}
    phase = "STATIC"
    try:
        spec.validate(OHLCV)
        if spec.kind != "STOCK_CROSS_SECTIONAL" or spec.clock != "close":
            raise ValueError("This panel supports only stock signals available at the close")
        if check:
            phase = "TEMPORAL"
            small, _ = worker.validate_values(spec, _sample)
            phase = "INSTRUMENT_ISOLATION"
            mapping = relabel_instruments(_sample)
            changed = worker.compute(spec, _sample.assign(instrument_id=_sample.instrument_id.map(mapping)))
            changed["instrument_id"] = changed.instrument_id.map(mapping)
            matched = small.merge(changed, on=research.KEYS, validate="one_to_one", suffixes=("", "_relabeled"))
            if not np.allclose(matched.value, matched.value_relabeled, rtol=1e-8, atol=1e-10, equal_nan=True):
                raise ValueError("Values depend on how instruments are ordered within a day")
        phase = "MARKET_COMPUTE"
        values = worker.compute(spec, _bars)
        selected = _needed.merge(values, on=research.KEYS, how="left", validate="one_to_one")
        write_parquet(output, selected)
    except (ValueError, TypeError, ArithmeticError, AssertionError, SyntaxError, KeyError) as error:
        detail = (type(error).__name__ if isinstance(error, AssertionError) else str(error)[:500])
        info |= {"status": f"FAILED_{phase}", "reason": detail}
    else:
        info |= {"status": "READY", "values_sha256": sha256_file(output), "matched_rows": len(selected),
                 "finite_rows": int(selected.value.notna().sum()), "ast_hash": spec.ast_hash}
    write_json(evidence, info)
    return info


def compute_factors(framework, root, rows, label, end, workers, *, check,
                    market_path=None, heads=("ten",), first=None):
    global _bars, _sample, _needed
    audit = root / "factor_audit" / label
    summary = audit / "summary.json"
    sources = {row["factor_id"]: row["source_sha256"] for row in rows}
    identity = {
        "end": end, "input_data_version": read(root / "audit/inherited_data.json")["data_version"],
        "framework_source": sha256_file(framework / "src/coalpha/factor.py"),
        "checked_on_development": check,
        "sources": sources,
    }
    memory = 4 if check else 8
    max_workers = 8 if check else 4
    if market_path is not None:
        identity.update({"factor_market_sha256": sha256_file(market_path), "heads": list(heads), "first_key": first})
        memory, max_workers = 12, 6
    freeze(audit / "identity.json", identity)
    if summary.is_file():
        saved = read(summary)
        if {row["factor_id"]: row["source_sha256"] for row in saved} == sources and all(
            _audit_values_match(audit, row, retry_market=not check) for row in saved
        ):
            return saved
    _bars, _needed = market_inputs(root, end, market_path=market_path, heads=heads, first=first)
    _sample = validation_sample(_bars) if check else None
    runner = partial(_local_factor, framework, root, label, check, memory)
    with ProcessPoolExecutor(min(workers, max_workers), mp_context=get_context("fork")) as pool:
        results = list(pool.map(runner, rows))
    _bars = _sample = _needed = None
    write_json(summary, results)
    return results


def _audit_values_match(audit, row, *, retry_market):
    if retry_market and row["status"] == "FAILED_MARKET_COMPUTE":
        return False
    if row["status"] != "READY":
        return True
    output = audit / f"{row['factor_id']}.parquet"
    return output.is_file() and sha256_file(output) == row["values_sha256"]


def frozen_design(root, factor_ids):
    ids = sorted(factor_ids)
    groups = [(key,) for key in ids] + list(combinations(ids, 2))
    for size in (3, 4):
        choices = sorted(combinations(ids, size), key=lambda x: digest(["factor_v1_sweep", x]))
        groups += choices[:8]
    if ids and tuple(ids) not in groups:
        groups.append(tuple(ids))
    further = (g for size in range(3, len(ids) + 1) for g in combinations(ids, size))
    for item in further:
        if len(groups) * len(BASES) >= MIN_VARIANTS:
            break
        if item not in groups:
            groups.append(item)
    matrix = {f"F1_{'E0' if base == baseline.E0 else 'CORE'}_{digest(group)[:16]}":
              {"base": base, "factors": list(group)} for base in BASES for group in groups}
    freeze(root / "matrix.json", {"periods": PERIODS, "design": matrix, "selection_fee": S0,
                                  "holdout_fees": list(COSTS), "max_finalists_per_base": 5})
    return matrix


def values_by_id(root, label, receipts):
    columns = {}
    for row in receipts:
        if row["status"] == "READY":
            key = row["factor_id"]
            values = pd.read_parquet(root / "factor_audit" / label / f"{key}.parquet")
            columns[key] = values.rename(columns={"date": "trade_date"}).set_index(KEYS).value
    return pd.DataFrame(columns)


def verify_value_prefix(prior, updated):
    keys = prior.index
    if not keys.isin(updated.index).all():
        raise ValueError("Frozen factor inputs lost earlier instrument dates")
    columns = list(updated.columns)
    if not np.allclose(prior[columns].to_numpy(), updated.reindex(keys).to_numpy(),
                       rtol=1e-8, atol=1e-10, equal_nan=True):
        raise ValueError("Frozen factor values changed when later observations were appended")


def admission(root, receipts, values):
    cutoff = DEVELOPMENT[1]
    targets, _ = research.stock_labels(root, cutoff)
    legal = research._stock_slice(targets, *DEVELOPMENT)
    index = pd.MultiIndex.from_frame(legal.rename(columns={"date": "trade_date"})[KEYS])
    overlap = values.reindex(index)
    usable, diagnostics = [], []
    for row in receipts:
        key = row["factor_id"]
        item = dict(row)
        if key in overlap:
            series = overlap[key]
            present = series.notna()
            dates = series[present].index.get_level_values("trade_date").nunique()
            item |= {"e0_development_rows": int(present.sum()), "e0_development_dates": int(dates),
                     "e0_development_coverage": float(present.mean())}
            if dates < 60 or present.mean() < .70 or series.nunique() < 2:
                item["status"] = "FAILED_R7_DEVELOPMENT_COVERAGE"
            else:
                alias = next((old for old in usable if any(
                    np.allclose(series, sign * overlap[old], rtol=1e-8, atol=1e-10, equal_nan=True)
                    for sign in (1, -1))), None)
                if alias:
                    item |= {"status": "DUPLICATE_DEVELOPMENT_VALUES", "alias_of": alias}
                else:
                    usable.append(key)
        diagnostics.append(item)
    write_json(root / "factor_admission.json", diagnostics)
    return usable


def _fit_variant(repo, root, first, last, core_fields, task):
    code, recipe = task
    fields = TEN_HEAD.features if recipe["base"] == baseline.E0 else core_fields
    features = {_factor_column(key): _fit_values[key].rename(_factor_column(key)) for key in recipe["factors"]}
    scores, models = accounts.refit_head(repo, root, TEN_HEAD, fields, features, code, first, last)
    write_json(root / "model_receipts" / f"{first}_{last}" / f"{code}.json", models)
    return code, scores, digest(models)


def _factor_column(key):
    return "archive_" + key.removeprefix("factor_")


def run_accounts(repo, root, original, stage, bounds, recipes, values, workers, *, resume, fees):
    global _fit_values
    first, last = pd.Timestamp(bounds[0]).year, pd.Timestamp(bounds[1]).year
    core = read(original / "audit/core_factor_freeze.json")
    frozen = read(original / "audit/baseline_signal_manifest.json")
    base_dir = original / "private/strategies" / baseline.E0
    risk = pd.read_parquet(base_dir / "daily_risk.parquet")
    signals = pd.read_parquet(base_dir / "signals.parquet")
    five = pd.read_parquet(original / "private/scopes/five_base.parquet",
                           filters=[("signal_date", ">=", pd.Timestamp(first, 1, 1)),
                                    ("signal_date", "<", pd.Timestamp(last + 1, 1, 1))])
    core_scores, core_models, gaps = core_combinations.core_forecasts(repo, original, core, first, last)
    left_heads = {baseline.E0: five, CORE: core_scores["five"]}
    plans = {
        baseline.E0: (signals, frozen),
        CORE: (apply_state(core_scores["fused"], risk), frozen | {"model_identity": digest(core_models)}),
    }
    _fit_values = values
    fit_variant = partial(_fit_variant, repo, root, first, last, core["core_features"]["ten"])
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        for done, (code, predicted, model_identity) in enumerate(pool.map(fit_variant, recipes.items()), 1):
            active = apply_state(fuse(left_heads[recipes[code]["base"]], predicted, gaps), risk)
            plans[code] = active, frozen | {"model_identity": model_identity, "factor_ids": recipes[code]["factors"]}
            if done % 10 == 0 or done == len(recipes):
                print(f"{stage} forecast fits {done}/{len(recipes)}", flush=True)
    _fit_values = None
    stages = native.STAGES
    native.STAGES = stages | {stage: bounds}
    try:
        accounts.run_stage(root, stage, plans, workers, resume, fees)
    finally:
        native.STAGES = stages
    return fit_book_results(root, stage, recipes, fees)


def fit_book_results(root, stage, recipes, fees):
    from coalpha.fitness import moving_block_ci

    output = []
    for fee in fees:
        folder = root / stage / "books" / fee
        controls = {base: read(folder / base / "summary.json")["terminal_nav"] for base in BASES}
        base_nav = {base: pd.read_parquet(folder / base / "nav.parquet", columns=["trade_date", "daily_return"])
                    for base in BASES}
        for code, recipe in recipes.items():
            current = read(folder / code / "summary.json")
            nav = pd.read_parquet(folder / code / "nav.parquet", columns=["trade_date", "daily_return"])
            e0 = base_nav[baseline.E0]
            pd.testing.assert_series_equal(e0.trade_date, nav.trade_date)
            delta_ci = moving_block_ci(nav.daily_return - e0.daily_return, size=20, draws=2000, seed=34)
            output.append({"stage": stage, "fee": fee, "variant": code, **recipe,
                           "terminal_nav": current["terminal_nav"], "e0_nav": controls[baseline.E0],
                           "core_nav": controls[CORE], "delta_vs_e0": current["terminal_nav"] - controls[baseline.E0],
                           "delta_vs_own_base": current["terminal_nav"] - controls[recipe["base"]],
                           "e0_daily_return_delta_ci95": delta_ci, "max_drawdown": current["max_dd"],
                           "sharpe": current["sharpe"], "trades": current["completed_trades"]})
    write_json(root / f"{stage}.json", output)
    return output


def shortlist(results):
    eligible = [row for row in results if row["delta_vs_e0"] > 0 and row["delta_vs_own_base"] > 0]
    selected = []
    for base in BASES:
        group = [row for row in eligible if row["base"] == base]
        group.sort(key=lambda row: (-row["delta_vs_e0"], len(row["factors"]), row["variant"]))
        selected.extend(group[:5])
    return {row["variant"]: {"base": row["base"], "factors": row["factors"]} for row in selected}


def publish(output, root):
    output.mkdir(parents=True, exist_ok=True)
    selection = read(root / "selection.json")
    finalists = read(root / "finalists.json")["recipes"]
    diagnostics = read(root / "factor_admission.json")
    holds = [row for name in ("historical_check", "extension") if (root / f"{name}.json").is_file()
             for row in read(root / f"{name}.json")]
    for name in ("manifest", "matrix", "factor_admission", "finalists"):
        write_json(output / f"{name}.json", read(root / f"{name}.json"))
    write_text(output / "selection.csv", pd.DataFrame(selection).to_csv(index=False))
    if holds:
        write_text(output / "paired_holdouts.csv", pd.DataFrame(holds).to_csv(index=False))
    statuses = Counter(x["status"] for x in diagnostics)
    total = len(selection)
    passes = sum(row["delta_vs_e0"] > 0 and row["delta_vs_own_base"] > 0 for row in selection)
    summary = {"archived_definitions": len(diagnostics), "admission_states": dict(statuses),
               "distinct_selection_experiments": total, "selection_passes": passes,
               "frozen_finalists": len(finalists), "holdout_accounts": len(holds)}
    winners = {}
    if len(holds) == len(finalists) * 2 * len(COSTS):
        for code in finalists:
            runs = [row for row in holds if row["variant"] == code]
            if all(row["delta_vs_e0"] > 0 and row["delta_vs_own_base"] > 0 for row in runs):
                no_noise = all(row["e0_daily_return_delta_ci95"] is not None
                               and row["e0_daily_return_delta_ci95"][0] > 0
                               for row in runs if row["fee"] == S0)
                winners[code] = "ROBUST_IN_HISTORICAL_CHECKS" if no_noise else "POSITIVE_BUT_UNCERTAIN"
            else:
                winners[code] = "NOT_ROBUST"
    summary["finalist_decisions"] = winners
    write_json(output / "summary.json", summary)
    lines = ["# Round34 因子_v1 组合检验", "",
             f"固定因子仓提交 {ARCHIVE}。原始费率下完成 {total} 个不同组合。"
             f"其中 {passes} 个在筛选期同时超过完整 E0 及各自输入底座对照，预先冻结 {len(finalists)} 个进入后续检查。", "",
             "分别在完整 E0 和原先冻结的核心字段上增加因子。保留各底座的 Five 头，新增因子只进入 Ten。"
             "复用原始训练窗口、标签成熟规则、预测掩码、开盘缺口预过滤、90/10 融合和 E0 每日风险控制。", "",
             "覆盖通过数据校验的单因子、全部两两组合、固定抽取的三项与四项组合及所有可用因子的组合。"
             "2022–2023 年用于筛选。2024–2025 年和 2026 年 1–11 月分别新开 30 万元账户并做四档费用检查。", "",
             "| 底座 | 筛选期组合数 | 同时超过该底座与 E0 | 最优一组相对 E0（元） |", "|---|---:|---:|---:|"]
    for base in BASES:
        group = [row for row in selection if row["base"] == base]
        if group:
            passed = sum(row["delta_vs_e0"] > 0 and row["delta_vs_own_base"] > 0 for row in group)
            lines.append(f"| {base} | {len(group)} | {passed} | {max(x['delta_vs_e0'] for x in group):+,.2f} |")
    if holds:
        lines += ["", "| 组合 | 2022–2023 增量（元） | 2024–2025 增量（元） | 2026 增量（元） | 结论 |",
                  "|---|---:|---:|---:|---|"]
        for code in finalists:
            record = next(row for row in selection if row["variant"] == code)
            by_stage = {row["stage"]: row["delta_vs_e0"] for row in holds if row["variant"] == code and row["fee"] == S0}
            a = f"{by_stage['historical_check']:+,.2f}" if "historical_check" in by_stage else "—"
            b = f"{by_stage['extension']:+,.2f}" if "extension" in by_stage else "—"
            lines.append(f"| {code} | {record['delta_vs_e0']:+,.2f} | {a} | {b} | {winners.get(code, '运行中')} |")
    lines += ["", "置信区间按交易日作区块配对。历史区间在以往轮次已有查看，这批结果用于研究诊断。", "",
              "[候选准入](factor_admission.json) · [组合矩阵](matrix.json) · [筛选期完整结果](selection.csv)"]
    if holds:
        lines[-1] += " · [冻结候选与费用结果](paired_holdouts.csv)"
    write_text(output / "REPORT.md", "\n".join(lines) + "\n")
    return summary


def run(repo, original, root, framework, framework_sha, output, workers, resume):
    rows, source = archive(framework)
    freeze(root / "manifest.json", {"archive_commit": ARCHIVE, "archive_sha256": source,
                                    "framework_commit": framework_sha, "selection": PERIODS["selection"],
                                    "development": DEVELOPMENT, "original_baseline": baseline.E0,
                                    "recipe_policy": "two bases, singles and pairs, up to eight fixed triples and quadruples, full set, then fill to minimum"})
    receipts = compute_factors(framework, root, rows, "selection", PERIODS["selection"][1], workers, check=True)
    values = values_by_id(root, "selection", receipts)
    usable = admission(root, receipts, values)
    matrix = frozen_design(root, usable)
    print(f"{len(usable)} usable factors; {len(matrix)} distinct selection recipes", flush=True)
    selected = run_accounts(repo, root, original, "selection", PERIODS["selection"], matrix, values,
                            workers, resume=resume, fees=(S0,))
    finalists = shortlist(selected)
    freeze(root / "finalists.json", {"recipes": finalists, "rule": "selection positive versus E0 and own base, top five per base"})
    publish(output, root)
    if not finalists:
        return
    factors = {key for recipe in finalists.values() for key in recipe["factors"]}
    final_rows = [row for row in rows if row["factor_id"] in factors]
    for name in ("historical_check", "extension"):
        span = PERIODS[name]
        receipts = compute_factors(framework, root, final_rows, name, span[1], workers, check=False)
        if any(x["status"] != "READY" for x in receipts):
            raise ValueError(f"A frozen factor failed market computation for {name}")
        updated = values_by_id(root, name, receipts)
        verify_value_prefix(values, updated)
        values = updated
        run_accounts(repo, root, original, name, span, finalists, values, workers, resume=resume, fees=tuple(COSTS))
        publish(output, root)
