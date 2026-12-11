"""Coordinate Round34 without exposing evaluation data to the mining loop."""
from collections import Counter
from functools import partial
from pathlib import Path
import subprocess
import sys

import pandas as pd

from core.round27.io import write_json, write_text
from core.round30_r7_v1.baseline import read
from core.round30_r7_v1.contract import COSTS, S0, STAGES
from core.round34_r7_v1 import baseline, history, opportunity
from core.stock_readonly import sha256_file

FRAMEWORK_COMMIT = "e5fc3c1472936eeb6e33c43a6fc913c0813ef151"


def framework(project):
    path = project / "CoAlpha"
    scope = subprocess.check_output(["git", "-C", str(path), "rev-parse", "--show-toplevel", "HEAD"],
                                    text=True).splitlines()
    if Path(scope[0]).resolve() != path.resolve():
        raise ValueError("CoAlpha needs an independent git checkout")
    code_ref = FRAMEWORK_COMMIT
    changed = subprocess.check_output(["git", "-C", str(path), "diff", "--name-only", code_ref,
                                       "--", "src", "upstream", "configs"], text=True)
    if changed:
        raise ValueError("Framework implementation differs from its pinned computation commit")
    sys.path.insert(0, str(path / "src"))
    return path, code_ref


def prepare_core(repo, root, workers):
    from core.round34_r7_v1 import core_factors

    baseline.require_parity(root)
    config = read(repo / "configs/round34_r7_v1/core_combinations.json")
    inherited = read(root / "audit/inherited_data.json")
    outcomes = opportunity.prepare(root, inherited, workers, end=config["selection"][1])
    return core_factors.prepare(repo, root, outcomes), outcomes


def mine(repo, project, root, args, *, pilot=False):
    path, ref = framework(project)
    from coalpha.factor import Factor, Sandbox
    from coalpha.llm import settings
    from coalpha.prompts import CONTRACT_VERSION, Prompts
    from coalpha.search import Search
    from coalpha.state import Blocked, digest, freeze
    from core.round34_r7_v1 import accounts, mining_search, research

    baseline.require_parity(root)
    prereg = read(repo / "configs/round34_r7_v1/preregistration.json")
    inherited = read(root / "audit/inherited_data.json")
    state_path = root / "audit" / ("pilot_status.json" if pilot else "mining_status.json")
    receipts = {"repository": "https://github.com/SelinaMai-source/CoAlpha-Reproduction",
                "commit": ref, "run_id": args.run_id, "mining_calls": 0, "used_for": ["CLI preflight"]}
    try:
        client = settings(path, "r7", role_cap=("COALPHA_R7_BUDGET_CNY", 20))
        if client.config.model != "deepseek-v4-pro":
            raise Blocked("MODEL_MISMATCH", "Round34 uses the configured deepseek-v4-pro model")
        gateway = client.gateway_usage_hint()
        sandbox = Sandbox(path)
        sandbox.probe()
    except Blocked as error:
        write_json(state_path, {"status": error.status, "reason": error.reason, "run_id": args.run_id,
                                "candidate_count": 0, "account_variants": 0})
        write_json(root / "framework_commit.json", receipts)
        return
    write_json(state_path, {"status": "RUNNING", "phase": "E0_DEVELOPMENT_INPUTS", "run_id": args.run_id,
                            "model": client.config.model})
    memory = history.evidence(repo, project, root / "audit/historical_factor_memory.json")
    labels = opportunity.prepare(root, inherited, args.workers, end=prereg["selection"][1])
    start, end = prereg["development"]
    frames = research.inputs(root, end)
    targets, training = research.stock_labels(root, end)
    config = read(repo / "configs/round34_r7_v1/mining_profile.json")
    config |= {"max_trials": prereg["max_trials"], "run_identity": digest([
        ref, args.run_id, prereg, read(root / "audit/baseline_sources.json"), inherited["data_version"],
        sha256_file(root / "audit/historical_factor_memory.json"), sha256_file(Path(research.__file__)),
        CONTRACT_VERSION, pilot,
    ]), "model": client.config.model, "generation_max_tokens": client.config.generation_max_tokens,
        "generation_batch_size": client.config.generation_batch_size, "reasoning_effort": client.config.reasoning_effort,
        "pilot": pilot, "json_mode": True}
    if pilot:
        config["diversified"] = False

    def fitness(spec, values):
        if spec.kind == "TIMING_DAY":
            if spec.timing not in {"T1", "T2"}:
                raise ValueError("Timing factor must declare T1 or T2")
            return research.timing_fitness(spec, values, labels.loc[labels.date.le(end)], start, end, controls=frames["day"])
        return research.stock_fitness(values, targets, training, start, end)

    overview = (
        "Research the R7 candidate pool and its actual executable exit return. "
        "Seek complementary information beyond the full archived Five and Ten rankers and E0 allocation. "
        "Use stock or conditional stock for Ten exit-aligned rank improvement. "
        "For cross-sectional ranks or aggregates, mask to r7_candidate on that date and include r7_candidate "
        "in fields. For rolling stock histories use the observed market bars without filtering to event days. "
        "Use date-only TIMING_DAY for fixed Top2 opportunity returns, with T1 for losses on risk-positive dates "
        "or T2 for opportunity on risk-zero dates. D+1 opening fields require clock=open. "
        "These already researched mechanisms are excluded: " + "; ".join(memory["banned_mechanisms"])
    )
    permitted = frames | {"day": frames["day"].drop(columns=research.CONTROLS_DAY)}
    fields = sorted((set(permitted["stock"]) | set(permitted["day"])) - {"date", "instrument_id"})
    prompts = Prompts(path, fields, "R7 actual executable exit", overview)
    protocol = digest([config["run_identity"], client.config.model, config["generation_max_tokens"],
                       config["generation_batch_size"], config["reasoning_effort"]])
    work = root / "private/search" / (args.run_id + "-pilot" if pilot else args.run_id) / protocol[:16]
    search = Search(work, client, prompts, sandbox, permitted, fitness, config,
                    novelty=lambda spec, values: history.duplicate(memory, spec))
    write_json(state_path, {"status": "RUNNING", "phase": "FACTOR_SEARCH", "run_id": args.run_id,
                            "model": client.config.model, "checkpoint": work.name})
    rows, status = search.execute("r7_incremental", task=partial(mining_search.run, search))
    receipts |= {"mining_calls": client.ledger.summary()["r7"]["calls"], "used_for": ["R7 generation and review"]}
    write_json(root / "framework_commit.json", receipts)
    trials = search.all_trials()
    write_json(root / "audit" / ("pilot_trials.json" if pilot else "trial_ledger.json"), trials)
    mining = {"status": status, "run_id": args.run_id, "candidate_count": len(rows),
              "reason": read(work / "status.json").get("reason", ""), "model": client.config.model,
              "checkpoint": work.name,
              "trial_outcomes": dict(Counter(row["status"] for row in trials)),
              "local_validated": len(list(search.gates.glob("*.json"))),
              "gateway_usage_hint": gateway["status"],
              "budget": client.ledger.summary()["r7"]}
    if pilot:
        if status == "COMPLETE" and not rows:
            mining["status"] = "PILOT_NO_EVALUATED_FACTOR"
        write_json(state_path, mining)
        return
    if not rows and status != "COMPLETE":
        write_json(state_path, mining)
        return

    sel_start, sel_end = prereg["selection"]
    # Selection sees data only after the generation loop returns.
    selected_frames = research.inputs(root, sel_end)
    outcomes, control_train = research.stock_labels(root, sel_end)
    qualified, decisions, samples = [], [], {}
    for row in rows:
        factor = Factor.from_dict(row)
        if not passes(row, factor, prereg):
            decisions.append({"factor_id": row["factor_id"], "decision": "DEVELOPMENT_GATE", "development": row.get("objective")})
            continue
        pilot = selected_frames["day" if factor.kind == "TIMING_DAY" else "stock"]
        values = sandbox.compute(factor, pilot)
        if factor.kind == "TIMING_DAY":
            score = research.timing_fitness(factor, values, labels, sel_start, sel_end, direction=row["direction"],
                                            threshold=row["threshold"], controls=selected_frames["day"])
        else:
            score = research.stock_fitness(values, outcomes, control_train, sel_start, sel_end,
                                            direction=row["direction"])
        allowed = passes(score, factor, prereg)
        decisions.append({"factor_id": row["factor_id"], "decision": "ELIGIBLE" if allowed else "SELECTION_GATE",
                          "development": row.get("objective"), "selection": score})
        if allowed:
            qualified.append(row | {"selection": score})
            samples[row["factor_id"]] = research.comparison_sample(
                factor, values, outcomes, labels, sel_start, sel_end, row["direction"]
            )
    e0_selection = accounts.screen_against_e0(repo, root, qualified, selected_frames, sandbox, args,
                                              (sel_start, sel_end))
    for decision in decisions:
        if decision["factor_id"] in e0_selection:
            native = e0_selection[decision["factor_id"]]
            decision["native_e0_selection"] = native
            decision["decision"] = "ELIGIBLE" if native["wealth_delta"] > 0 else "E0_NATIVE_GATE"
    ordered = sorted((row for row in qualified if e0_selection[row["factor_id"]]["wealth_delta"] > 0),
                     key=lambda row: (-e0_selection[row["factor_id"]]["wealth_delta"], row["factor_id"]))
    counts = Counter()
    frozen = []
    for row in ordered:
        group = "timing" if row["kind"] == "TIMING_DAY" else "stock"
        if counts[group] >= prereg[f"max_{group}_groups"]:
            continue
        counts[group] += 1
        frozen.append(row)
    if status == "COMPLETE":
        freeze(root / "audit/frozen_factors.json", frozen)
    else:
        write_json(work / "partial_selection.json", frozen)
    write_json(root / "audit/factor_decisions.json", decisions)
    dispositions = Counter((trial.get("operation", "other"), trial["status"]) for trial in trials)
    write_json(root / "audit/selection_diagnostics.json", {
        "selection_dates": [sel_start, sel_end], "search_status": status,
        "shortlist_similarity": research.shortlisted_similarity(frozen, samples),
        "operation_trial_counts": [{"operation": op, "status": outcome, "count": count}
                                   for (op, outcome), count in sorted(dispositions.items())],
    })
    write_json(state_path, mining | {"frozen_count": len(frozen) if status == "COMPLETE" else 0,
                                     "provisional_count": len(frozen) if status != "COMPLETE" else 0})


def passes(score, spec, prereg):
    if score.get("objective") is None or score["objective"] <= 0 or score["valid_dates"] < prereg["min_dates"]:
        return False
    return spec.kind != "TIMING_DAY" or min(score["active"], score["inactive"]) >= prereg["min_timing_active_inactive"]


def evaluate(repo, project, root, args):
    path, ref = framework(project)
    from coalpha.factor import Sandbox
    from coalpha.state import Blocked, digest, freeze
    from core.round34_r7_v1 import accounts, core_combinations, research

    baseline.require_parity(root)
    evidence = root / "audit/frozen_factors.json"
    if not evidence.is_file():
        raise Blocked("NO_FROZEN_FACTORS", "Finish development and selection before evaluating accounts")
    if read(root / "framework_commit.json")["commit"] != ref:
        raise ValueError("Frozen candidates require their original computation commit")
    rules = read(evidence)
    freeze(root / "audit/evaluation_identity.json", {"freeze_hash": digest(rules), "framework": ref,
                                                      "preregistration": read(root / "audit/preregistration.json")})
    runner = Sandbox(path)
    runner.probe()
    prereg = read(root / "audit/preregistration.json")
    groups = accounts.rule_groups(rules, include_combinations=True)
    bounds = prereg["selection"]
    selection = accounts.selection_accounts(repo, root, groups, research.inputs(root, bounds[1]),
                                            runner, args, bounds) if groups else {}
    eligible = [code for code, score in selection.items() if score["wealth_delta"] > 0]
    primary = min(eligible, key=lambda code: (-selection[code]["wealth_delta"], len(groups[code]), code),
                  default=None)
    freeze(root / "audit/e0_combination_selection.json", {"primary": primary, "accounts": selection,
                                                           "factor_ids": {code: [r["factor_id"] for r in group]
                                                                          for code, group in groups.items()}})
    result = {}
    for stage, (_, end) in STAGES.items():
        plans = accounts.account_plans(repo, root, groups, research.inputs(root, end), runner, stage) if groups else {}
        accounts.run_stage(root, stage, plans, args.workers, args.resume)
        result[stage] = {code: {fee: accounts.summarize(root, stage, code, fee) for fee in COSTS}
                         for code in (baseline.E0, *plans)}
        write_json(root / "audit" / f"{stage}-paired.json", result[stage])
    left, right = result.values()
    decisions = {}
    for code in left:
        if code == baseline.E0:
            continue
        verdict = (accounts.verdict(left[code][S0], right[code][S0]) if code == primary
                   else "EXPLORATORY")
        if verdict == "PAPER_TRADE_CANDIDATE" and any(
            book[code][fee]["wealth_delta"] <= 0 for fee in COSTS for book in (left, right)
        ):
            verdict = "INSUFFICIENT_EVIDENCE"
        decisions[code] = verdict
    write_json(root / "audit/decisions.json", decisions)
    core = read(root / "audit/core_factor_freeze.json")
    core_combinations.evaluate(repo, root, core, rules, runner, args)


def report(repo, project, root):
    path, _ = framework(project)
    from core.round34_r7_v1 import accounts, core_combinations

    proof = baseline.require_parity(root)
    dest = repo / "result/round34_r7_v1"
    dest.mkdir(parents=True, exist_ok=True)
    audit = dest / "audit"
    state_file = root / "audit/mining_status.json"
    state = read(state_file) if state_file.exists() else {"status": "NOT_RUN", "candidate_count": 0}
    keys = ("baseline_identity.json", "framework_commit.json", "audit/e0_parity.json",
            "audit/baseline_sources.json", "audit/baseline_signal_manifest.json",
            "audit/opportunity_counts_2023-12-31.json", "audit/mining_status.json",
            "audit/factor_decisions.json", "audit/frozen_factors.json", "audit/decisions.json",
            "audit/selection_diagnostics.json", "audit/baseline_single_factors.json", "audit/core_factor_freeze.json",
            "audit/combination_selection.json", "audit/combination_decisions.json", "audit/primary_vs_core.json",
            "audit/core_selection_control.json")
    for key in keys:
        source = root / key
        if source.exists():
            write_json(dest / key, read(source))
    memory = read(root / "audit/historical_factor_memory.json")
    write_json(audit / "historical_factor_memory.json",
               {"sources": memory["sources"], "counts": dict(Counter(x["status"] for x in memory["memory"])),
                "banned_mechanisms": memory["banned_mechanisms"], "r33_references": memory["r33_references"],
                "private_memory_sha256": sha256_file(root / "audit/historical_factor_memory.json")})
    run_root = root / "private/search" / state.get("run_id", "round34-r7-v1")
    attempts, all_trials = [], []
    for status_path in sorted(run_root.glob("**/status.json")):
        checkpoint = str(status_path.parent.relative_to(run_root))
        outcome = read(status_path)
        trials = read(status_path.with_name("trial_ledger.json"))
        all_trials.extend(row | {"checkpoint": checkpoint} for row in trials)
        attempts.append({key: outcome[key] for key in ("status", "reason", "candidates", "trial_states")}
                        | {"checkpoint": checkpoint})
    write_json(audit / "trial_ledger.json", all_trials)
    write_json(audit / "search_attempts.json", attempts)
    parsed_count = sum(isinstance(row.get("candidate"), dict) for row in all_trials)
    rows, spans, calendar_periods = [], [], []
    for stage, fees in proof.items():
        for fee in fees:
            metrics = accounts.summarize(root, stage, baseline.E0, fee)
            summary = metrics["account"]
            rows.append({"stage": stage, "fee": fee, "experiment": baseline.E0, **{
                col: summary.get(col) for col in ("terminal_nav", "total_return", "cagr", "sharpe",
                                                   "max_dd", "completed_trades", "runtime_seconds", "average_exposure", "turnover", "trading_costs",
                                                  "buy_fills", "rejected_orders", "terminal_positions", "unrealized_pnl")
            }})
            if fee == S0:
                spans.extend({"stage": stage, "span": name, **pair["e0"]} for name, pair in metrics["periods"].items())
                for frequency, period_metrics in metrics["calendar_periods"].items():
                    calendar_periods.extend({"stage": stage, "frequency": frequency, "period": period, **values}
                                            for period, values in period_metrics.items())
        comparison = root / "audit" / f"{stage}-paired.json"
        if comparison.exists():
            data = read(comparison)
            for strategy, fees in data.items():
                for result in fees.values():
                    for key in ("e0", "account"):
                        result[key].pop("books", None)
            write_json(audit / comparison.name, data)
    table = pd.DataFrame(rows)
    table.to_csv(dest / "baseline_accounts.csv", index=False)
    pd.DataFrame(spans).to_csv(dest / "baseline_subperiods.csv", index=False)
    pd.DataFrame(calendar_periods).to_csv(dest / "baseline_calendar_periods.csv", index=False)
    stage_names = list(STAGES)
    a, b = [proof[name][S0] for name in stage_names]
    decisions = read(root / "audit/decisions.json") if (root / "audit/decisions.json").exists() else {}
    combination_file = root / "audit/combination_selection.json"
    combination = read(combination_file) if combination_file.exists() else {"matrix": {}, "primary": None}
    combo_decisions_file = root / "audit/combination_decisions.json"
    combo_decisions = read(combo_decisions_file) if combo_decisions_file.exists() else {}
    core_file = root / "audit/core_factor_freeze.json"
    core = read(core_file)["core_features"] if core_file.exists() else {}
    combo_rows = []
    for stage in stage_names:
        source = root / f"audit/{stage}-core-combinations.json"
        if not source.exists():
            continue
        book = read(source)
        write_json(audit / source.name, book)
        for name, fees in book.items():
            for fee, row in fees.items():
                period = row["periods"].get("historical_check")
                combo_rows.append({
                    "stage": stage, "fee": fee, "experiment": name, "new_factor_count": len(combination["matrix"].get(name, [])),
                    "new_factors": " ".join(combination["matrix"].get(name, [])),
                    "terminal_nav": row["account"]["terminal_nav"], "wealth_delta_vs_e0": row["wealth_delta"],
                    "wealth_delta_vs_core": row["wealth_delta_vs_core"],
                    "total_return": row["account"]["total_return"], "sharpe": row["account"]["sharpe"],
                    "max_drawdown": row["account"]["max_dd"], "trades": row["account"]["completed_trades"],
                    "historical_check_return": period["account"]["return"] if period else None,
                    "historical_check_return_delta_vs_e0": period["account"]["return"] - period["e0"]["return"] if period else None,
                    "decision": combo_decisions.get(name),
                })
    if combo_rows:
        write_text(dest / "core_combinations_accounts.csv", pd.DataFrame(combo_rows).to_csv(index=False))
    single_file = root / "audit/baseline_single_factors.json"
    if single_file.exists():
        rows = []
        for head, records in read(single_file)["stock"].items():
            for item in records:
                for period in ("core_calibration", "core_confirmation", "development", "selection"):
                    metrics = item[period]
                    rows.append({"head": head, "factor": item["factor"], "status": item["status"], "period": period,
                                 "direction": item["direction"], **{key: metrics[key] for key in (
                                     "rank_ic", "ic", "rank_icir", "upper_minus_lower", "coverage", "valid_dates",
                                 )}})
        write_text(dest / "baseline_single_factor_metrics.csv", pd.DataFrame(rows).to_csv(index=False))
    core_lines = []
    if core:
        core_lines = [
            "## Baseline V1 单因子和核心组合", "",
            "Five 14 项、Ten 13 项逐头使用各自原生标签和共同候选掩码，另诊断 7 项风险层字段。"
            "用 2018–2019 年确定单因子方向，2020–2021 年核验方向稳定性，再按 RankIC、分组收益、"
            "覆盖率和冗余门槛冻结核心输入。2022–2023 年保留为新增因子与组合筛选期。", "",
            *[f"- {head.title()} 核心输入为 " + "、".join(f"`{field}`" for field in fields) + "。"
              for head, fields in core.items()],
            "", "[单因子汇总](baseline_single_factor_metrics.csv) · [逐年指标及风险层审计](audit/baseline_single_factors.json)",
            "",
        ]
        control = root / "audit/core_selection_control.json"
        if control.exists():
            sample = read(control)
            core_lines += [
                f"2022–2023 年独立筛选账户各以 30 万元空仓开账。E0 终值 {sample['e0_terminal_cny']:,.2f} 元，"
                f"核心账户终值 {sample['core_terminal_cny']:,.2f} 元。",
                "", "[筛选期账户对照](audit/core_selection_control.json)", "",
            ]
    if combo_rows:
        chosen = combination["primary"]
        labels = dict(zip(stage_names, ("2018–2025", "2026 年 1–11 月"), strict=True))
        core_lines += [
            f"核心账户走 Stock 原生引擎。冻结的新因子组合共 {len(combination['matrix'])} 个。"
            "组合按新增因子数量展开，择时信号对同类日期只触发一次原规则。", "",
            "| 原始费用 | 核心账户终值（元） | 相对 E0（元） |", "|---|---:|---:|",
            *[f"| {labels[row['stage']]} | {row['terminal_nav']:,.2f} | {row['wealth_delta_vs_e0']:+,.2f} |"
              for row in combo_rows if row["experiment"] == core_combinations.CORE and row["fee"] == S0],
            "", "[两阶段及四档费用组合总表](core_combinations_accounts.csv)", "",
            f"筛选期预先选出的主组合为 `{chosen}`，结论为 `{combo_decisions.get(chosen, '待评估')}`。"
            if chosen else "当前没有获得可进入正式组合检验的主组合。", "",
        ]
    lines = [
        "# Round34 R7 Baseline V1 与 CogAlpha 增量研究", "",
        "唯一基准为 `R7_FS01122_DUAL90_10_CLEAN`。两个阶段独立以 30 万元空仓开账，"
        "沿用原生 Stock 引擎和四档费用。四档费用在两个阶段均按 10 种账本精确通过 Round33 对照。", "",
        "| 原始费用 | 日期 | E0 终值（元） | 已平仓交易 |", "|---|---|---:|---:|",
        f"| 第一阶段 | 2018-01-01 至 2025-12-31 | {a['terminal_nav']:,.2f} | {a['completed_trades']} |",
        f"| 第二阶段 | 2026-01-01 至 2026-11-30 | {b['terminal_nav']:,.2f} | {b['completed_trades']} |", "",
        "第一阶段包含开发和筛选期，连续账户的子区间统计见 `baseline_subperiods.csv`。"
        "2026 是既往多轮已查看的历史延伸检验。年、月、费用压力、资金使用、拒单及期末未平仓数据见同目录 CSV。", "",
        *core_lines,
        f"挖掘状态为 **{state['status']}**，已记录候选定义 {parsed_count} 个，通过开发评估 {state.get('candidate_count', 0)} 个，"
        f"冻结候选数 {state.get('frozen_count', 0)}。"
        + (f"运行记录为 {state['reason']}。" if state.get("reason") else ""), "",
        "[挖掘检查点](audit/search_attempts.json) · [候选与失败记录](audit/trial_ledger.json)", "",
        f"独立机会标签使用 12 万元参考买入预算，截止 2023 年 12 月 31 日，"
        "保留合法拒单的现金，并区分无候选和未成熟。结果与原基线采用相同的开盘成交假设。", "",
        "模拟观察分类以 `audit/decisions.json` 为准。" if decisions else "当前没有模拟观察候选。",
        "",
        "[研究参考与筛选诊断](../../configs/round34_r7_v1/research_reference.md)", "",
        "续跑时在 CoAlpha 用 `.venv/bin/python -m coalpha doctor --gateway-usage` 查看配置和网关用量，"
        "再从本检出运行 `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "
        "python3 scripts/run_round34_r7_v1.py --stage all --run-id round34-r7-v1 --resume`。",
    ]
    if (dest / "revision_20261211/REPORT.md").exists():
        lines[2:2] = ["[2026-12-11 完整 E0、输入时点与消融复核](revision_20261211/REPORT.md)", ""]
    write_text(dest / "ROUND34_R7_V1_REPORT.md", "\n".join(lines) + "\n")


def revision_inputs(root, revision):
    baseline.require_parity(root)
    inputs = ["data", "private/scopes", f"private/strategies/{baseline.E0}"]
    inputs.extend(f"audit/{name}.json" for name in (
        "e0_parity", "core_factor_freeze", "baseline_sources", "baseline_signal_manifest", "inherited_data",
        "preregistration", "opportunity_counts_2023-12-31",
    ))
    inputs.extend(f"private/opportunities-through-2023-12-31.{suffix}" for suffix in ("parquet", "json"))
    inputs.extend(f"{stage}/books/{fee}/{baseline.E0}" for stage in STAGES for fee in COSTS)
    for name in inputs:
        old, new = root / name, revision / name
        if not old.exists():
            raise ValueError(f"Required original artifact is absent: {name}")
        new.parent.mkdir(parents=True, exist_ok=True)
        if not new.exists():
            new.symlink_to(old.resolve(), target_is_directory=old.is_dir())
        if not new.is_symlink() or new.resolve() != old.resolve():
            raise ValueError(f"Revised study does not point to the original artifact: {name}")


def run(repo, project, root, revision, args):
    if args.stage == "all" and not (root / "audit/e0_parity.json").exists():
        baseline.replay(repo, project, root, args.workers, args.resume)
    if args.stage == "core":
        framework(project)
        core = prepare_core(repo, root, args.workers)[0]
        from core.round34_r7_v1 import core_combinations

        core_combinations.evaluate(repo, root, core, [], None, args, finalized=False)
        report(repo, project, root)
        return
    if args.stage == "report":
        from core.round34_r7_v1 import revision_report

        if revision.exists():
            revision_report.publish(repo, revision)
        report(repo, project, root)
        return

    framework(project)
    revision_inputs(root, revision)
    if args.stage in {"input-audit", "all"}:
        from core.round34_r7_v1 import research

        prereg = read(revision / "audit/preregistration.json")
        write_json(revision / "audit/input_audit.json",
                   research.input_audit(revision, prereg["development"][1], prereg["selection"][1]))
    if args.stage in {"ablation", "all"}:
        from core.round34_r7_v1 import ablation

        ablation.run(repo, root, revision / "ablation", args.workers, args.resume)
    if args.stage in {"pilot", "mine", "all"}:
        mine(repo, project, revision, args, pilot=True)
        pilot = read(revision / "audit/pilot_status.json")
        if args.stage != "pilot":
            if pilot["status"] == "COMPLETE" and pilot["candidate_count"]:
                mine(repo, project, revision, args)
            else:
                write_json(revision / "audit/mining_status.json",
                           {"status": "PILOT_BLOCKED", "pilot_status": pilot["status"],
                            "reason": pilot.get("reason", ""), "run_id": args.run_id})
    if args.stage == "evaluate" or (args.stage == "all" and (revision / "audit/frozen_factors.json").exists()):
        evaluate(repo, project, revision, args)
    from core.round34_r7_v1 import revision_report

    revision_report.publish(repo, revision)
