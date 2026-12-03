"""Read verified Round28.1 aggregates and write the publishable report."""

import json
import os
import subprocess
import sys

import pandas as pd

from core.round27.io import write_json, write_text
from core.round28.contract import REPO, STAGES
from core.round28.report import md, percent
from core.stock_readonly import sha256_file

from .contract import BASE, FLAGS

S0 = "ROUND7_FLAT_5BP"


def check_tests(root, filename):
    runner = "import first_board_hermes, pytest, sys; sys.exit(pytest.main(sys.argv[1:]))"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO)]),
           "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    cmd = [sys.executable, "-c", runner, "-q", "-p", "no:cacheprovider", "--basetemp", str(root / "private/pytest"), filename]
    result = subprocess.run(cmd, env=env, cwd=REPO, capture_output=True, text=True)
    (root / "logs/tests.log").write_text(result.stdout + result.stderr)
    result.check_returncode()
    write_json(root / "audit/tests.json", {"status": "PASS", "module": filename, "output": result.stdout.strip()})


def budget_figure(root, budget):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for ax, (stage, frame) in zip(axes, budget.groupby("stage"), strict=True):
        table = frame.loc[frame["fee"].eq(S0)].set_index("factor")
        factors = table.index.to_list()
        axes_values = list(range(len(factors)))
        scaling = 1e6 if stage.startswith("stage1") else 1e3
        for offset, field, caption in [(-.17, "native_vs_E0_cny", "Native budget"),
                                       (.17, "frozen_vs_E0_cny", "Frozen E0 budget")]:
            ax.bar([x + offset for x in axes_values], table[field] / scaling, width=.31, label=caption)
        ax.axhline(0, color="#444444", linewidth=.7)
        ax.set_xticks(axes_values, factors)
        ax.set_title("2018–2025" if stage.startswith("stage1") else "2026 Jan–Nov")
        ax.set_ylabel("Delta vs E0 (million CNY)" if scaling == 1e6 else "Delta vs E0 (thousand CNY)")
        ax.legend()
    fig.savefig(root / "diagnostics/budget_comparison.png", dpi=160)
    plt.close(fig)


def report(project, root, old):
    check_tests(root, "tests/test_round28_1.py")
    audit = root / "audit"
    diag = root / "diagnostics"
    bridge = json.loads((audit / "bridge.json").read_text())
    h8 = json.loads((audit / "h8_reconstruction.json").read_text())
    blind = json.loads((audit / "f3_adjustment_check.json").read_text())
    cond = pd.read_csv(diag / "f3_ic_by_stage.csv")
    cond = cond.loc[cond["head"].eq("ten")]
    oof = pd.read_csv(diag / "baseline_oof.csv").query('dimension == "era"')
    leg = pd.read_csv(diag / "baseline_price_segments.csv").query('dimension == "era" and through_rank == 2')
    actual = pd.read_csv(diag / "baseline_extended_holds.csv").query('dimension == "era"')
    lot = pd.read_csv(diag / "lot_attribution.csv")
    budget = pd.concat([pd.read_csv(root / stage / "budget_replay.csv") for stage in STAGES], ignore_index=True)
    positions = pd.read_csv(diag / "bridge_predictions.csv")
    row = lot.loc[lot["stage"].str.startswith("stage2") & lot["fee"].eq(S0)].set_index("factor")
    f1, f2 = row.loc["F1"], row.loc["F2"]
    b2 = budget.loc[budget["stage"].str.startswith("stage2") & budget["fee"].eq(S0)].set_index("factor")
    budget_figure(root, budget)
    ten = oof.loc[oof["head"].eq("ten")].set_index("period")
    five = oof.loc[oof["head"].eq("five")].set_index("period")
    measured = leg.set_index("period")
    trade_return = actual.set_index("period")
    f3_formal = cond.loc[cond["pool"].eq("formal_model")].set_index("stage")
    f3_2026 = f3_formal.loc["stage2_2026_0101_1130"]
    text = [
        "# Round28.1 有限复核",
        "**继续保留 baseline_v5。** 原历史/2026 分化得到部分账本解释。F1 的 2026 结果仍可观察，F2 的改善对预算与资金路径敏感，F3 可归档。",
        f"起点为 `{BASE}`。核验并复用 Round28 的 360 个模型、80 套正式账本和 800 个账本文件哈希。实际执行 8 次 E0 预算提取和 16 次指定诊断回放。所有提取账本的净值、成交、拒单、费用和计划逐行与归档一致。0 次新训练，0 次远程下载。",
        "`CURRENT_BASELINE_CHANGED = FALSE` · `PRODUCTION_CONFIG_CHANGED = FALSE` · `AUTO_PROMOTE = FALSE`",
        "## 桥接与 F3 数据复核",
        f"原冻结候选面板止于 2026-07-01，固定重建 2026-06-02 至 2026-07-01。使用真实日线、分钟、封单、资金流、行业和 Hermes PCV/BCVP 原生数据，候选的共同键 {bridge['same_candidates']} 条，旧/新独有 {bridge['only_frozen']}/{bridge['only_rebuilt']} 条。"
        f"各头各重算 {int(positions['common_predicted'].min())} 条共同预测，种子 17 模型分数改变 {int(positions['changed_seed17_raw_scores'].sum())} 条，原排序改变 {int(positions['changed_original_rank'].sum())} 条。",
        f"H8 采用 D 日后复权收盘价除以包含 D 在内最近 20 条有效成交记录的最高后复权收盘价再减 1。旧值 {h8['paired']:,} 个对比，匹配 {h8['within_tolerance']:,} 个，延伸新增控制值 {h8['extension_finite']:,} 个。"
        f"复权盲点在 F3 可用窗口中命中 {blind['inside_finite_F3_windows']} 条，其中能与已公告生效公司行动匹配的有 {blind['inside_windows_with_matching_announced_action']} 条。直接对照原始参考价和公司行动，处置及证据见审核记录。",
        md(["阶段", "Ten 样本池", "行数", "F3 覆盖", "控制覆盖", "旧条件 IC 天数", "修复后天数", "修复后条件 IC"], [
            [r.stage, r.pool, r.rows, percent(r.factor_coverage), percent(r.control_coverage), r.old_valid_days,
             r.conditional_days, f"{r.conditional_ic:+.4f}"] for r in cond.itertuples(index=False)]),
        f"修复后，2026 正式 Ten 池的 F3 条件 IC 为 {f3_2026.conditional_ic:+.4f}，有效日由 {f3_2026.old_valid_days} 增至 {f3_2026.conditional_days}。"
        "全期条件结果方向与预先设定的负向机制相反，无法推翻正式账户结论。",
        "同值使用平均秩分组，同一零值或非零值不会被拆到不同分组。每日唯一值、零值、同值率、分位及未解决权重质量均可复核。正式模型的确定性股票代码平局规则照常使用。",
        "[候选/特征重建](diagnostics/bridge_fields.csv) · [模型前向重算](diagnostics/bridge_predictions.csv) · [条件 IC 逐月](diagnostics/f3_ic_by_month.csv) · [同值和剩余质量](diagnostics/f3_ties_daily.csv) · [复权审核](audit/f3_adjustment_check.json)",
        "## E0 的阶段分化",
        "下表为缺口过门后的融合 Top2。价格段以已经成熟的复权对数收益计算；实际交易费用和净利润另由账本统计。",
        md(["时期", "D 收盘到买入开盘", "买入日内", "D+1 收盘到 D+2 收盘", "固定买入后合计", "固定段有效数"], [
            [r.period, percent(r.pre_buy_log_mean, True), percent(r.buy_day_log_mean, True), percent(r.day2_log_mean, True),
             percent(r.post_buy_fixed_log_mean, True), r.post_buy_fixed_log_n] for r in leg.itertuples(index=False)]),
        md(["时期", "Head", "OOF RankIC", "NDCG", "有效日"], [
            [r.period, r.head, f"{r.rank_ic:+.4f}", f"{r.ndcg:.4f}", r.valid_ic_days] for r in oof.itertuples(index=False)]),
        md(["时期", "平仓", "单笔实际净收益", "实际尾部 p05", "延长持有段有效笔数", "延长段均值"], [
            [r.period, r.closed, percent(r.mean_actual_net_ret, True), percent(r.actual_net_p05, True),
             r.subsequent_hold_rows, percent(r.extended_log_mean, True)] for r in actual.itertuples(index=False)]),
        f"从 2024–2025 到 2026，Ten RankIC 从 {ten.loc['2024–2025', 'rank_ic']:+.4f} 到 {ten.loc['2026', 'rank_ic']:+.4f}，"
        f"Five 从 {five.loc['2024–2025', 'rank_ic']:+.4f} 到 {five.loc['2026', 'rank_ic']:+.4f}，两个 Head 的这个截面排名指标都略升。"
        f"同期 Top2 买入前对数收益由 {percent(measured.loc['2024–2025', 'pre_buy_log_mean'], True)} 升至 {percent(measured.loc['2026', 'pre_buy_log_mean'], True)}，"
        f"固定买入后收益由 {percent(measured.loc['2024–2025', 'post_buy_fixed_log_mean'], True)} 降至 {percent(measured.loc['2026', 'post_buy_fixed_log_mean'], True)}。"
        f"实际平仓单笔净收益由 {percent(trade_return.loc['2024–2025', 'mean_actual_net_ret'], True)} 降至 {percent(trade_return.loc['2026', 'mean_actual_net_ret'], True)}。"
        "证据支持 2026 的优势较多发生在买入前，买入后绝对收益变弱，资金路径和预算对候选间差额也有影响。",
        "[漏斗、换手和波动](diagnostics/baseline_funnel.csv) · [限价制度观察](diagnostics/baseline_observed_limit_bands.csv) · [拒单](diagnostics/baseline_buy_rejections.csv) · [各年及 2026 各月开盘前后收益](diagnostics/baseline_price_segments.csv) · [各头 OOF](diagnostics/baseline_oof.csv)",
        "## 交易归因与预算回放",
        f"2026 S0，F1 相对 E0 增加 ¥{f1.wealth_change_cny:,.2f}。新增减移除的平仓 PnL 为 ¥{f1.closed_added_less_removed_cny:+,.2f}，公共平仓 PnL 差 ¥{f1.closed_common_pnl_delta_cny:+,.2f}。"
        f"按绝对影响选出的五个最大新增/移除交易，合计影响 ¥{f1.top5_absolute_changed_lots_signed_pnl_cny:+,.2f}。冻结 E0 预算后相对 E0 为 ¥{b2.loc['F1', 'frozen_vs_E0_cny']:+,.2f}。",
        f"2026 S0，F2 相对 E0 增加 ¥{f2.wealth_change_cny:,.2f}。新增减移除的平仓 PnL 为 ¥{f2.closed_added_less_removed_cny:+,.2f}，公共平仓 PnL 差 ¥{f2.closed_common_pnl_delta_cny:+,.2f}。"
        f"按原生 lot（含期末持仓）拆公共差额，股数 ¥{f2.common_quantity_cny:+,.2f}、费用前每股损益 ¥{f2.common_per_share_cny:+,.2f}、"
        f"显式费用 ¥{f2.common_explicit_fee_cny:+,.2f}、实际滑点 ¥{f2.common_slippage_cny:+,.2f}。冻结后落至 ¥{b2.loc['F2','frozen_vs_E0_cny']:+,.2f}。",
        md(["阶段", "因子", "费用", "原生对 E0（元）", "冻结对 E0（元）", "原生对冻结（元）"],
           [[r.stage, r.factor, r.fee, f"{r.native_vs_E0_cny:+,.2f}", f"{r.frozen_vs_E0_cny:+,.2f}",
             f"{r.native_vs_frozen_cny:+,.2f}"] for r in budget.itertuples(index=False)]),
        "原生预算基数是 D+1 开盘按全账户标记的 NAV。冻结的是 E0 在相同阶段、费用、执行日、袖套及名次槽位的裁剪前比例。之后仍由候选自己的 NAV、袖套现金、整手和可交易性决定成交。比较无法进一步把选股与路径反馈完全分离。股数、每股损益、费用和期末未实现损益已经对账到期末财富。",
        "[预算对比图](diagnostics/budget_comparison.png) · [全部 24 个阶段/费用/因子的精确 lot 分项](diagnostics/lot_attribution.csv) · [八次提取与十六次回放核验](audit/budget_execution.json) · [服务器私有账本索引](audit/private_ledger_manifest.csv)",
        "## 决策",
        "2026 仍是固定延伸期。本轮未发现能够解释两阶段差异的桥接口径变化。F1 仅保留观察价值，F2 仅保留预算敏感性诊断，F3 完整条件 IC 与账户证据一起归档。所有结果仅针对各自固定路径。",
    ]
    write_text(root / "ROUND28_1_REPORT.md", "\n\n".join(text) + "\n")
    write_text(root / "REPRODUCE.md", """# Round28.1 复现

在服务器已连接的课题目录中使用既有 ZyQuant 及 Round28 可验证档案。私有账本存放在 `result/round28_1/<阶段>/books/`。

```bash
cd '/home/mxy/Stock/课题/一进二策略/research/round28_1_publish'
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python scripts/run_round28_1.py --resume --workers 8
```

使用 `--through data|features|train|backtest|analysis|report` 可停在对应阶段。加 `--publish` 可正常提交并推送研究分支。原始文件、供应商数据和逐笔订单保留服务器。
""")
    write_json(audit / "report_verification.json", {"status": "COMPLETE", "base": BASE,
               "report_sha256": sha256_file(root / "ROUND28_1_REPORT.md"), "quote_assumption": "OPEN_INFORMATION and daily clip",
               "matched_lot_max_abs_error_cny": float(lot["reconciliation_error_cny"].abs().max()), **FLAGS})
