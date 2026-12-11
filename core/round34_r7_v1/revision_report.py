"""Publish reproducible audit summaries alongside the original Round34 report."""
import pandas as pd

from core.round27.io import write_json, write_text
from core.round30_r7_v1.baseline import read


def publish(repo, revision):
    output = repo / "result/round34_r7_v1/revision_20261211"
    lines = ["# Round34 E0 增量与时点复核", "",
             "本轮使用完整 E0 作新因子的主要对照，精简核心账户作为辅助诊断。"
             "原 Round34 的模型、冻结范围和原生账本保存在原目录。", ""]
    audit = revision / "audit"
    for name in ("input_audit", "pilot_status", "pilot_trials", "mining_status", "trial_ledger",
                 "frozen_factors", "selection_diagnostics", "e0_combination_selection",
                 "factor_decisions", "decisions"):
        path = audit / f"{name}.json"
        if path.exists():
            write_json(output / f"{name}.json", read(path))
    receipt = revision / "framework_commit.json"
    if receipt.exists():
        write_json(output / "framework_commit.json", read(receipt))
    for path in sorted(audit.glob("stage*-paired.json")):
        books = read(path)
        for fees in books.values():
            for account in fees.values():
                account["account"].pop("books", None)
                account["e0"].pop("books", None)
        write_json(output / path.name, books)
    dates = audit / "input_audit.json"
    if dates.exists():
        data = read(dates)
        count = data["prefix_equal_rows"]
        lines += [f"扩大截取日期后，共同历史中的 {count['stock']:,} 行股票输入和 "
                  f"{count['day']:,} 行日期输入逐值相同。"
                  "时点审计另列停牌、行情不可用以及缺少成熟标签的样本。", "",
                  "[输入审计](input_audit.json)", ""]
    ledger = revision / "ablation/results.json"
    if ledger.exists():
        rows = read(ledger)
        groups = sorted({row["variant"] for row in rows if row["removed_features"]})
        deltas = {name: [item["delta_cny"] for item in rows if item["variant"] == name] for name in groups}
        lower = sum(len(values) == 3 and all(x < 0 for x in values) for values in deltas.values())
        higher = sum(len(values) == 3 and all(x > 0 for x in values) for values in deltas.values())
        write_text(output / "ablation.csv", pd.DataFrame(rows).to_csv(index=False))
        write_json(output / "ablation_design.json", read(revision / "ablation/design.json"))
        lines += [f"原费用下比较 {len(groups)} 个删减变体，涵盖两头的单字段和因子家族。"
                  "每个区间均以 30 万元空仓开账。保留原训练掩码、原合并权重和 E0 每日风险控制。", "",
                  f"三个区间终值都低于 E0 的删减变体有 {lower} 个，都高于 E0 的有 {higher} 个。"
                  "结果及置信区间用于探索性诊断，未调整多重比较。", "",
                  "| 区间 | E0 终值（元） | 延后一交易日终值（元） |", "|---|---:|---:|",
                  *[f"| {x['period']} | {x['e0_terminal_nav']:,.2f} | {x['terminal_nav']:,.2f} |"
                    for x in rows if x["variant"] == "R34_E0_DELAYED_ONE_SESSION"], "",
                  "延后组保留原排名和分配信号，整体移后一交易日，再由原生引擎按可用开盘行情处理。"
                  "该对照衡量信号延迟敏感性。同日盘中延迟成交仍需要逐笔或分钟数据及独立成交规则。", "",
                  "[全部消融与配对区块置信区间](ablation.csv) · [冻结实验设计](ablation_design.json)", ""]
    candidate = revision / "archived_candidate.json"
    if candidate.exists():
        row = read(candidate)
        write_json(output / "archived_candidate.json", row)
        lines += ["## 旧候选的补充诊断", "",
                  f"存档候选 {row['factor_id'][:12]} 用于复核。"
                  f"开发期对完整 E0 的残差 RankIC 为 {row['development_objective']:+.4f}，"
                  f"筛选期为 {row['selection_objective']:+.4f}。"
                  f"2022–2023 年单因子加入 E0 的原生账户终值差为 {row['native']['wealth_delta']:+,.2f} 元。",
                  "", "[候选诊断记录](archived_candidate.json)", ""]
    pilot = audit / "pilot_status.json"
    if pilot.exists():
        state = read(pilot)
        lines += [f"DeepSeek 小样本验证状态为 {state['status']}，"
                  f"完成端到端评估的候选数为 {state['candidate_count']}。", "",
                  "[小样本运行记录](pilot_status.json)", ""]
    write_text(output / "REPORT.md", "\n".join(lines).rstrip() + "\n")
