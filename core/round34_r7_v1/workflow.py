"""Coordinate Round34 without exposing evaluation data to the mining loop."""
from collections import Counter
from pathlib import Path
import subprocess
import sys

import pandas as pd

from core.round27.io import write_json, write_text
from core.round30_r7_v1.baseline import read
from core.round30_r7_v1.contract import COSTS, S0, STAGES
from core.round34_r7_v1 import baseline, history, opportunity
from core.stock_readonly import sha256_file


def framework(project):
    path = project / "CoAlpha"
    scope = subprocess.check_output(["git", "-C", str(path), "rev-parse", "--show-toplevel", "HEAD"],
                                    text=True).splitlines()
    if Path(scope[0]).resolve() != path.resolve():
        raise ValueError("CoAlpha needs an independent git checkout")
    code_ref = subprocess.check_output(["git", "-C", str(path), "rev-parse", "refs/tags/round34-compute"],
                                       text=True).strip()
    changed = subprocess.check_output(["git", "-C", str(path), "diff", "--name-only", code_ref,
                                       "--", "src", "upstream", "configs"], text=True)
    if changed:
        raise ValueError("Framework implementation differs from its pinned computation commit")
    sys.path.insert(0, str(path / "src"))
    return path, code_ref


def mine(repo, project, root, args):
    path, ref = framework(project)
    from coalpha.factor import Factor, Sandbox
    from coalpha.llm import settings
    from coalpha.prompts import Prompts
    from coalpha.search import Search
    from coalpha.state import Blocked, digest, freeze
    from core.round34_r7_v1 import research

    baseline.require_parity(root)
    prereg = read(repo / "configs/round34_r7_v1/preregistration.json")
    memory = history.evidence(repo, project, root / "audit/historical_factor_memory.json")
    inherited = read(root / "audit/inherited_data.json")
    labels = opportunity.prepare(root, inherited, args.workers)
    state_path = root / "audit/mining_status.json"
    receipts = {"repository": "https://github.com/SelinaMai-source/CoAlpha-Reproduction",
                "commit": ref, "run_id": args.run_id, "mining_calls": 0, "used_for": ["CLI preflight"]}
    try:
        client = settings(path, "r7")
        sandbox = Sandbox(path)
        sandbox.probe()
    except Blocked as error:
        write_json(state_path, {"status": error.status, "reason": error.reason, "run_id": args.run_id,
                                "candidate_count": 0, "account_variants": 0})
        write_json(root / "framework_commit.json", receipts)
        return
    start, end = prereg["development"]
    frames = research.inputs(root, end)
    targets, training = research.stock_labels(root, end)
    config = read(path / "configs/profiles.json")["r7_incremental"]
    config |= {"max_trials": prereg["max_trials"], "run_identity": digest([
        ref, args.run_id, prereg, read(root / "audit/baseline_sources.json"), inherited["data_version"],
        sha256_file(root / "audit/historical_factor_memory.json"),
    ]), "model": client.config.model}

    def fitness(spec, values):
        if spec.kind == "TIMING_DAY":
            return research.timing_fitness(spec, values, labels.loc[labels.date.le(end)], start, end, controls=frames["day"])
        return research.stock_fitness(values, targets, training, start, end)

    overview = (
        "Research the R7 candidate pool and its actual executable exit return. "
        "Use stock or conditional stock for Ten exit-aligned rank improvement. "
        "Use date-only TIMING_DAY for fixed Top2 opportunity returns, with T1 for losses on risk-positive dates "
        "or T2 for opportunity on risk-zero dates. D+1 opening fields require clock=open. "
        "These already researched mechanisms are excluded: " + "; ".join(memory["banned_mechanisms"])
    )
    permitted = frames | {"day": frames["day"].drop(columns=research.CONTROLS_DAY)}
    fields = sorted((set(permitted["stock"]) | set(permitted["day"])) - {"date", "instrument_id"})
    prompts = Prompts(path, fields, "R7 actual executable exit", overview)
    work = root / "private/search" / args.run_id
    search = Search(work, client, prompts, sandbox, permitted, fitness, config,
                    novelty=lambda spec, values: history.duplicate(memory, spec))
    rows, status = search.execute("r7_incremental")
    receipts |= {"mining_calls": client.ledger.summary()["r7"]["calls"], "used_for": ["R7 generation and review"]}
    write_json(root / "framework_commit.json", receipts)
    trials = search.all_trials()
    write_json(root / "audit/trial_ledger.json", trials)
    if not rows and status != "COMPLETE":
        write_json(state_path, {"status": status, "run_id": args.run_id, "candidate_count": 0})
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
            score = research.stock_fitness(values, outcomes, control_train, sel_start, sel_end, direction=row["direction"])
        allowed = passes(score, factor, prereg)
        decisions.append({"factor_id": row["factor_id"], "decision": "ELIGIBLE" if allowed else "SELECTION_GATE",
                          "development": row.get("objective"), "selection": score})
        if allowed:
            qualified.append(row | {"selection": score})
            samples[row["factor_id"]] = research.comparison_sample(
                factor, values, outcomes, labels, sel_start, sel_end, row["direction"]
            )
    ordered = sorted(qualified, key=lambda row: (-row["selection"]["objective"], row["factor_id"]))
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
    write_json(state_path, {"status": status, "run_id": args.run_id, "candidate_count": len(rows),
                            "frozen_count": len(frozen) if status == "COMPLETE" else 0,
                            "provisional_count": len(frozen) if status != "COMPLETE" else 0,
                            "budget": client.ledger.summary()["r7"]})


def passes(score, spec, prereg):
    if score.get("objective") is None or score["objective"] <= 0 or score["valid_dates"] < prereg["min_dates"]:
        return False
    return spec.kind != "TIMING_DAY" or min(score["active"], score["inactive"]) >= prereg["min_timing_active_inactive"]


def evaluate(repo, project, root, args):
    path, ref = framework(project)
    from coalpha.factor import Sandbox
    from coalpha.state import Blocked, digest, freeze
    from core.round34_r7_v1 import accounts, research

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
    result = {}
    for stage, (_, end) in STAGES.items():
        plans = accounts.account_plans(repo, root, rules, research.inputs(root, end), runner, stage) if rules else {}
        accounts.run_stage(root, stage, plans, args.workers, args.resume)
        result[stage] = {code: {fee: accounts.summarize(root, stage, code, fee) for fee in COSTS}
                         for code in (baseline.E0, *plans)}
        write_json(root / "audit" / f"{stage}-paired.json", result[stage])
    left, right = result.values()
    decisions = {}
    for code in left:
        if code == baseline.E0:
            continue
        verdict = accounts.verdict(left[code][S0], right[code][S0])
        if verdict == "PAPER_TRADE_CANDIDATE" and any(
            book[code][fee]["wealth_delta"] <= 0 for fee in COSTS for book in (left, right)
        ):
            verdict = "INSUFFICIENT_EVIDENCE"
        decisions[code] = verdict
    write_json(root / "audit/decisions.json", decisions)


def report(repo, project, root):
    path, _ = framework(project)
    from core.round34_r7_v1 import accounts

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
            "audit/selection_diagnostics.json")
    for key in keys:
        source = root / key
        if source.exists():
            write_json(dest / key, read(source))
    memory = read(root / "audit/historical_factor_memory.json")
    write_json(audit / "historical_factor_memory.json",
               {"sources": memory["sources"], "counts": dict(Counter(x["status"] for x in memory["memory"])),
                "banned_mechanisms": memory["banned_mechanisms"], "r33_references": memory["r33_references"],
                "private_memory_sha256": sha256_file(root / "audit/historical_factor_memory.json")})
    trial_path = root / "audit/trial_ledger.json"
    write_json(audit / "trial_ledger.json", read(trial_path) if trial_path.exists() else [])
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
    lines = [
        "# Round34 R7 Baseline V1 与 CogAlpha 增量研究", "",
        "唯一基准为 `R7_FS01122_DUAL90_10_CLEAN`。两个阶段独立以 30 万元空仓开账，"
        "沿用原生 Stock 引擎和四档费用。四档费用在两个阶段均按 10 种账本精确通过 Round33 对照。", "",
        "| 原始费用 | 日期 | E0 终值（元） | 已平仓交易 |", "|---|---|---:|---:|",
        f"| 第一阶段 | 2018-01-01 至 2025-12-31 | {a['terminal_nav']:,.2f} | {a['completed_trades']} |",
        f"| 第二阶段 | 2026-01-01 至 2026-11-30 | {b['terminal_nav']:,.2f} | {b['completed_trades']} |", "",
        "第一阶段包含开发和筛选期，连续账户的子区间统计见 `baseline_subperiods.csv`。"
        "2026 是既往多轮已查看的历史延伸检验。年、月、费用压力、资金使用、拒单及期末未平仓数据见同目录 CSV。", "",
        f"挖掘状态为 **{state['status']}**，实际候选数 {state.get('candidate_count', 0)}，"
        f"冻结候选数 {state.get('frozen_count', 0)}。"
        + (f"阻塞原因见 `audit/mining_status.json`。" if state.get("reason") else ""), "",
        f"独立机会标签使用 12 万元参考买入预算，截止 2023 年 12 月 31 日，"
        "保留合法拒单的现金，并区分无候选和未成熟。结果与原基线采用相同的开盘成交假设。", "",
        "模拟观察分类以 `audit/decisions.json` 为准。" if decisions else "当前没有模拟观察候选。",
        "",
        "[研究参考与筛选诊断](../../configs/round34_r7_v1/research_reference.md)", "",
        "续跑时在 CoAlpha 用 `.venv/bin/python -m coalpha doctor --probe-api` 核验模型和计费，"
        "再从本检出运行 `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "
        "python3 scripts/run_round34_r7_v1.py --stage all --run-id round34-r7-v1 --resume`。",
    ]
    write_text(dest / "ROUND34_R7_V1_REPORT.md", "\n".join(lines) + "\n")


def run(repo, project, root, args):
    if args.stage == "all" and not (root / "audit/e0_parity.json").exists():
        baseline.replay(repo, project, root, args.workers, args.resume)
    if args.stage in {"mine", "all"}:
        mine(repo, project, root, args)
    if args.stage == "evaluate" or (args.stage == "all" and (root / "audit/frozen_factors.json").is_file()):
        evaluate(repo, project, root, args)
    if args.stage in {"report", "all"}:
        report(repo, project, root)
