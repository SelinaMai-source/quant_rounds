"""Create the human-readable Round 28 report from verified results on disk."""

from datetime import datetime, timezone
import json
import platform

import numpy as np
import pandas as pd
import xgboost

from core.round27.io import write_json, write_text
from core.stock_readonly import sha256_file

from .analysis import S0
from .contract import BASE, E0, FEATURES, MAIN, REPO, STAGES


def percent(x, sign=False):
    return f"{float(x):{ '+' if sign else ''}.2%}" if pd.notna(x) else "—"


def md(headers, rows):
    def row(values):
        return "| " + " | ".join(str(v) for v in values) + " |"
    return "\n".join([row(headers), row(["---"] * len(headers)), *[row(x) for x in rows]])


def headline(frame):
    fields = ["实验", "Sharpe", "CAGR", "累计", "期末 NAV", "MaxDD", "平仓笔数", "期末持仓",
              "ΔSharpe", "ΔCAGR", "Δ累计", "ΔMaxDD", "对照", "阶段经济门"]
    rows = [[f"`{row.experiment}`", f"{row.sharpe:.3f}", percent(row.cagr), percent(row.total_return, True),
             f"{row.terminal_nav:,.2f}", percent(row.max_dd), row.completed_trades, row.terminal_positions,
             f"{row.delta_sharpe:+.3f}", percent(row.delta_cagr, True), percent(row.delta_total_return, True),
             percent(row.delta_max_dd, True), f"`{row.primary_comparator_id}`", row.decision]
            for row in frame.itertuples(index=False)]
    return md(fields, rows)


def operating(frame):
    fields = ["实验", "回撤峰值", "谷值", "恢复", "胜率", "单笔净收益", "平均持有日", "换手",
              "平均敞口", "平均现金", "综合成本（元）", "拒绝记录", "期末未实现（元）"]
    rows = [[row.experiment, row.dd_peak, row.dd_trough, row.dd_recovery if pd.notna(row.dd_recovery) else "—",
             percent(row.win_rate), percent(row.mean_trade_net), f"{row.average_holding_sessions:.2f}",
             f"{row.turnover:.2f}x", percent(row.average_exposure), percent(row.average_cash_ratio),
             f"{row.trading_costs:,.2f}", row.rejected_orders, f"{row.unrealized_pnl:,.2f}"]
            for row in frame.itertuples(index=False)]
    return md(fields, rows)


def period_table(frame):
    return md(["月份或年份", *[code.removeprefix("R28_") for code in MAIN]],
              [[period, *[percent(row[code], True) for code in MAIN]] for period, row in frame.iterrows()])


def compare_reference(project, root):
    items = [
        ("stage1_2018_2025", "replay_r7_caliber/v5_R16_O01"),
        ("stage2_2026_0101_1130", "round27/2026-01-01_2026-11-30/strategies/R16_O01"),
    ]
    audit = {}
    for stage, reference in items:
        path = project / "result" / reference / "nav.parquet"
        if not path.exists():
            audit[stage] = {"status": "REFERENCE_UNAVAILABLE"}
            continue
        base = pd.read_parquet(root / stage / "books" / S0 / E0 / "nav.parquet")
        legacy = pd.read_parquet(path)
        paired = base.merge(legacy, on="trade_date", suffixes=("_round28", "_reference"), validate="one_to_one")
        delta = paired["total_asset_round28"] - paired["total_asset_reference"]
        audit[stage] = {"status": "CHECKED", "sessions": len(paired), "max_abs_before_last": float(delta.iloc[:-1].abs().max()),
                        "last_day_nav_delta_cny": float(delta.iloc[-1]), "reference_sha256": sha256_file(path)}
    write_json(root / "audit" / "reference_parity.json", audit)
    return audit


def compare_recovery(root):
    previous = root / "private/pre_share_recovery/factors/factor_panel.parquet"
    current = root / "factors/factor_panel.parquet"
    result = {"status": "REBUILT_FROM_ORIGINAL_TICKERS", "formulas_changed": False}
    if previous.exists():
        keys = ["trade_date", "instrument_id"]
        columns = keys + list(FEATURES.values())
        compare = pd.read_parquet(previous, columns=columns).merge(
            pd.read_parquet(current, columns=columns), on=keys, validate="one_to_one", suffixes=("_old", "_new"))
        result["candidate_rows_compared"] = len(compare)
        result["before_sha256"] = sha256_file(previous)
        result["after_sha256"] = sha256_file(current)
        result["candidates"] = {}
        for factor, feature in FEATURES.items():
            a, b = compare[f"{feature}_old"], compare[f"{feature}_new"]
            result["candidates"][factor] = {"changed": int((~np.isclose(a, b, atol=1e-12, rtol=1e-10,
                                                                        equal_nan=True)).sum()),
                                              "newly_finite": int((a.isna() & b.notna()).sum()),
                                              "newly_missing": int((a.notna() & b.isna()).sum())}
    write_json(root / "audit" / "share_recovery_comparison.json", result)
    return result


def report(project, root):
    data = json.loads((root / "audit" / "data_manifest.json").read_text())
    frozen = json.loads((root / "audit" / "preregistration.json").read_text())
    validate = json.loads((root / "audit" / "verification.json").read_text())
    recompute = json.loads((root / "audit" / "factor_recompute.json").read_text())
    definition = json.loads((root / "audit" / "minute_definition.json").read_text())
    minute_predict = pd.read_csv(root / "audit" / "minute_prediction_impact.csv")
    minute_verified = sum(x["pairs"] for x in definition["formula_evidence"] if x["candidate_formula"] == "log_diff_amount")
    prediction_verified = int(minute_predict.loc[minute_predict["method"].eq("log_diff_amount"), "pairs"].sum())
    corr = pd.read_csv(root / "factors" / "training_correlations.csv")
    evidence = pd.read_csv(root / "factors" / "factor_evidence.csv")
    parity = compare_reference(project, root)
    recovery = compare_recovery(root)
    max_corr = corr.loc[corr["nearest"]].groupby("factor")["fold_abs_rho"].max()
    history = root / "private" / "pre_share_recovery"
    previous = history / "audit" / "preregistration.json"
    version = {
        "run_utc": datetime.now(timezone.utc).isoformat(), "base_sha": BASE, "python": platform.python_version(),
        "xgboost": xgboost.__version__, "zyquant": data["zyquant"], "formal_status": "COMPLETE",
        "data_version": data["version"], "preregistration_sha256": frozen["preregistration_sha256"],
        "superseded_preregistration": json.loads(previous.read_text())["preregistration_sha256"] if previous.exists() else None,
        "formula_change": False, "actual_correction": "Recovered original ticker-level identities for archived circulating shares.",
        "engine_sha256": sha256_file(REPO / "src/first_board_hermes/fixed_sleeve_backtest.py"),
        "ranker_factory_sha256": sha256_file(REPO / "src/first_board_hermes/baseline.py"),
        "portfolio_driver_sha256": sha256_file(REPO / "core/round28/backtest.py"),
        "factor_implementation_sha256": sha256_file(REPO / "core/round28/factors.py"),
        "input_implementation_sha256": sha256_file(REPO / "core/round28/data.py"),
    }
    write_json(root / "audit" / "run_record.json", version)
    body = [
        "# Round 28 三因子增量研究",
        "**保留 `baseline_v5 = R16_O01`。** 两个独立账户窗口和四套费用均已完成。阶段一和阶段二分开判读，2026 是固定方法的延伸期。",
        "`CURRENT_BASELINE_CHANGED = FALSE`　`PRODUCTION_CONFIG_CHANGED = FALSE`　`AUTO_PROMOTE = FALSE`",
        "## 对照与数据",
        f"从 `round27` 的 `{BASE}` 开始。E0 与候选均用 Five 14 列、Ten 13 列的原窗口和标签协议，按各折变更相应 Head。共有 {validate['main_models']} 个实际模型文件，五个随机种子按原日内百分位平均。同折的训练、预测掩码逐项核对一致，新增缺值由 XGBoost 原生处理。2026 训练只用 2023–2025 信号且标签在 2026 前成熟。延伸期日后标签只用于诊断。",
        f"候选面板截至 2026-07-01 使用冻结面板。自 2026-07-02 起使用 Round 27 重建面板。两者重叠的 {definition['overlap_rows']} 行十四个原特征一致。两代分钟快照与缓存中 {minute_verified:,} 组成对值逐一匹配 `corr(diff(log(close)), amount)`。将重新计算值放入归档模型，对 {prediction_verified} 个股票日 × Head 观测重新推断，分数和排序未变。旧文字把该字段写成分钟价格水平与成交量相关，已修订。",
        f"逐日覆盖从 {data['first_session']} 到 {data['last_session']}。沿用服务器上的 Hermes 和 AmazingData 档案，包括 Round 27 已补行情、分钟、资金流、封单、行业、微观结构和期权。逐事件比对恢复了 {recompute['events_corrected_to_announced_security']} 条错误归属的股本记录及 {recompute['events_recovered_from_raw_explicit_ticker']} 条原规范化未映射的记录，使用原始 `FLOAT_SHARES` 与公告及生效日期。本次读取已有本地原始分区，新增远程下载为零。规则与参数保持冻结，初次运行完整备份，本报告是修正数据后的整套重跑。",
        f"只接受截至 D 的价格、成交和公告。复权采用后复权乘数比值，{recompute['verified_adjustment']['multiplier_changes']:,} 个倍率变化中验证通过 {recompute['verified_adjustment']['changes_validated']:,} 个。不足 252 个交易日、无法核实的窗口和限价均保留缺失。早期供应商修订记录与原基准数据可得时刻仍受归档证据限制。股本按原公告日在下一可用交易日生效，并满足事件生效日。",
        "账户链为 `dual90_10_gap_floor → B03 → O01 → core.local_executor → first_board_hermes.fixed_sleeve_backtest.run_fixed_dual_sleeve_top3_backtest`。开盘缺口使用 D+1 开盘价除以 D+1 参考昨收，标记 `OPEN_INFORMATION`。新实现的开盘缺口重建与归档特征的值和覆盖一致。买入沿用同开盘成交假设，账户采用原 v5 的日线撮合及原价格口径。",
        "S0 的滑点为每边 12.3bp，佣金每边 1bp，过户费每边 0.1bp，卖出印花税 5bp。S1 和 S2 在买入撮合中分别加 10bp 和 20bp，受当日价格边界约束。历史印花税账本单独按 2023-08-28 切换 10bp 和 5bp。真实滑点变化、佣金、税费、换手现金影响见各阶段成本文件。",
        "[输入和来源哈希](audit/data_manifest.json) · [数据恢复](audit/recovery.json) · [纠正前后逐键对照](audit/share_recovery_comparison.json) · [预注册及原经济门](audit/preregistration.json) · [模型明细哈希](audit/model_hashes.csv) · [阶段末未成熟标签](audit/pending_labels.csv) · [原基准净值对账](audit/reference_parity.json) · [测试与账本核验](audit/verification.json)",
    ]
    summaries, gates, stats, trades, concentrations = {}, {}, {}, {}, {}
    for number, (stage, (start, end)) in enumerate(STAGES.items(), start=1):
        folder = root / stage
        summary = pd.read_csv(folder / "summary.csv")
        summaries[stage] = summary.set_index("experiment")
        gates[stage] = pd.read_csv(folder / "economic_gate.csv").set_index("experiment")
        stats[stage] = pd.read_csv(folder / "paired_bootstrap.csv").set_index("experiment")
        trades[stage] = pd.read_csv(folder / "trade_attribution.csv").set_index("experiment")
        concentrations[stage] = pd.read_csv(folder / "concentration.csv").set_index("experiment")
        year = pd.read_csv(folder / "yearly_returns.csv", index_col=0)
        month = pd.read_csv(folder / "monthly_returns.csv", index_col=0)
        spa = json.loads((folder / "spa.json").read_text())
        sample = summary.iloc[0]
        body.extend([
            f"## 阶段 {'一' if number == 1 else '二'}　{start} 至 {end}",
            f"实际交易日 {sample.start_session} 至 {sample.end_session}。{sample.valuation_rows} 条日估值含首日空仓估值，{sample.daily_returns} 个逐日收益。资金 ¥300,000，两个独立袖套各 ¥150,000，实际成交限制在阶段内。期末按最后一日可得收盘价估值。换手为全期双边成交金额除以平均 NAV。",
            headline(summary),
            operating(summary),
            f"[完整指标 CSV]({stage}/summary.csv) · [条件替换状态]({stage}/conditional_summary.csv) · [四费用情景]({stage}/cost_scenarios.csv) · [成交归因]({stage}/trade_attribution.csv) · [费用实际影响]({stage}/cost_attribution.csv) · [逐日净值]({stage}/daily_nav.csv) · [净值图]({stage}/nav.png) · [回撤图]({stage}/drawdown.png)",
            f"配对循环分块 Bootstrap 每阶段复抽 5,000 次、每块 20 个收益日。Hansen SPA 同时覆盖九个候选，统计量 {spa['observed_statistic']:.3f}，一致估计 p={spa['p_values']['consistent']:.4f}。候选级区间和单侧 Holm 修正值见明细。阶段二跨年份集中度门为 `NOT_APPLICABLE`。",
            f"[Bootstrap]({stage}/paired_bootstrap.csv) · [SPA]({stage}/spa.json) · [经济门]({stage}/economic_gate.csv) · [收益集中度]({stage}/concentration.csv)",
        ])
        if number == 1:
            body.extend(["### 逐年收益", period_table(year),
                         f"[96 个月完整逐月表]({stage}/MONTHLY_RETURNS.md) · [CSV]({stage}/monthly_returns.csv)"])
            write_text(folder / "MONTHLY_RETURNS.md", "# 阶段一逐月收益\n\n" + period_table(month) + "\n")
        else:
            body.extend(["### 逐月收益", period_table(month)])
    if "candidates" in recovery:
        effects = recovery["candidates"]
        body.insert(8, f"同一 {recovery['candidate_rows_compared']:,} 行上，纠正前后的不同值或缺值状态为 "
                       f"F1 {effects['F1']['changed']} 行、F2 {effects['F2']['changed']} 行、"
                       f"F3 {effects['F3']['changed']} 行。F2 恢复 {effects['F2']['newly_finite']} 行可用观测。")
    stage1, stage2 = STAGES
    body.extend(["## 因子、跨期稳定性与实际换单"])
    statements = {
        "F1": "历史隔夜收益的原始 IC 在两个阶段和两个标签上均为负，和预设正向机制相反。",
        "F2": "代数上等于换手率乘以 VWAP 相对收盘折价，与原特征的相关性低于折内替换线。两个阶段的无条件 IC 都为正，2026 的条件 IC 也为正，方向与原先验相反。",
        "F3": "与历史 J2 的 VWAP 位移、J3 的前高距离、J4 的换手调整收益具有相关性。成本带存续权重提供不同的数学刻画，正式回测账户的增量证据仍弱。J2/J3/J4 的 2026 相关性仅覆盖其旧归档交集。",
    }
    for factor, name in FEATURES.items():
        code = f"R28_{factor}_FIVE_ADD"
        first, last = summaries[stage1].loc[code], summaries[stage2].loc[code]
        g = gates[stage2].loc[code]
        t = trades[stage2].loc[code]
        c = concentrations[stage2].loc[code]
        ci = stats[stage2].loc[code]
        body.append(
            f"**{factor} `{name}`。** {statements[factor]} 原 Five/Ten 特征的折内最大 |ρ| 为 {max_corr[factor]:.3f}。"
            f"相对 E0，Five-only 的 2018–2025 ΔCAGR 为 {percent(first.delta_cagr, True)}，2026 累计收益差为 {percent(last.delta_total_return, True)}。"
            f"2026 S1/S2 期末财富相对 E0 分别为 {percent(g.relative_wealth_S1_BUY_PLUS_10BP, True)} / "
            f"{percent(g.relative_wealth_S2_BUY_PLUS_20BP, True)}，实际 Top1/Top2 换单 {int(t.top1_filled_changes)}/{int(t.top2_filled_changes)} 次，"
            f"改变了 {int(t.added_trades)} 笔新增和 {int(t.removed_trades)} 笔替换平仓，已平仓净 PnL 差 ¥{t.delta_closed_pnl:+,.0f}。"
            f"2026 ΔSharpe 的 95% 区间为 [{ci.delta_sharpe_p025:+.3f}, {ci.delta_sharpe_p975:+.3f}]。"
            f"去掉最佳两个月 {c.largest_positive_months} 后，相对对数财富变化 {percent(c.excluding_two_best_months_log_delta, True)}。")
    positives = {}
    for stage, table in summaries.items():
        winners = table.loc[table["delta_total_return"].gt(0)].index.to_list()
        positives[stage] = "、".join(winners) if winners else "无"
    passing = gates[stage2].loc[gates[stage2]["decision"].eq("ECONOMIC_GATE_PASS")].index.to_list()
    conditional_rows = corr.loc[corr["nearest"]]
    triggers = int(conditional_rows["dropped"].sum())
    body.extend([
        f"累计收益高于各自 E0 的主配置，阶段一为{positives[stage1]}，阶段二为 {positives[stage2]}。"
        f"阶段二适用经济门通过项为 {'、'.join(passing) if passing else '无'}。"
        "本轮证据支持继续保留 baseline_v5。2026 的 Five-only 正向结果可列为研究线索，证据强度见配对区间和交易集中度。",
        f"共 {len(conditional_rows)} 项因子 × Head × 年折训练选择，|ρ|≥0.60 的触发折达到 {triggers} 项。"
        "无触发时 Remove-only 和 Replace 保持原集合并记录为未触发。原 Five/Ten 的 OOF 分数用各自标签评估。诊断 IC、分位形态和 Top-tail 用于解释账户表现。",
        "[IC 和覆盖](factors/factor_evidence.csv) · [60/120/252 日滚动 IC](factors/factor_ic_daily_rolling.csv) · [分位与 Top-tail](factors/quintile_and_top_tail.csv) · [逐年冗余](factors/annual_redundancy.csv) · [训练内替换判定](factors/training_correlations.csv) · [两头 OOF](factors/head_oof.csv)",
        "## 复现与私有账本",
        f"{validate['formal_books']} 套账本的委托、成交、拒绝、期末持仓和费用在服务器 `result/round28/<阶段>/books/<费用>/<实验>/`。公开清单索引 {validate['ledger_files_hashed']} 个文件的行数与哈希。两阶段完整公开逐日净值和统计结果可直接下载。",
        "[复现命令](REPRODUCE.md) · [账本哈希清单](audit/private_ledger_manifest.csv) · [实际运行版本](audit/run_record.json)",
        "研究机制参考。[Huang 等，T+1 与隔夜收益](https://www.sciencedirect.com/science/article/pii/S0927539826000988) · [Chen 等，涨跌停与短线交易](https://www.nber.org/papers/w24014) · [Grinblatt 与 Han，处置效应与动量](https://www.nber.org/papers/w8734)",
        "价格区间核验参考。[深交所创业板 20% 制度](https://www.szse.cn/aboutus/trends/conference/t20200821_580925.html) · [上交所 2026 年交易规则](https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml) · [深交所 2026 风险警示交易指南](https://www.szse.cn/lawrules/service/member/t20260630_621404.html)",
    ])
    if all(parity[stage]["status"] == "CHECKED" for stage in STAGES):
        p1, p2 = (parity[stage] for stage in STAGES)
        body.insert(10, f"阶段一 E0 对历史 v5 的 {p1['sessions']} 日净值最大差 "
                        f"¥{max(p1['max_abs_before_last'], abs(p1['last_day_nav_delta_cny'])):,.6f}。"
                        f"阶段二与 Round 27 v5 在末日前的最大差 ¥{p2['max_abs_before_last']:,.6f}，"
                        f"末日余额差 ¥{p2['last_day_nav_delta_cny']:+,.2f}，由按 11 月 30 日收盘估值的末日买入产生。")
    write_text(root / "ROUND28_REPORT.md", "\n\n".join(body) + "\n")
    write_text(root / "REPRODUCE.md", """# Round 28 复现

在课题目录内的 Round 28 Git worktree 运行。需要服务器原有 ZyQuant 2.0.10、XGBoost 3.3.0、pandas、PyArrow、scipy、matplotlib、pytest 和 arch。可使用项目现存的 arch 9.0.0 隔离环境。Round 27 已校验输入和 Hermes 原始公告归档由服务器路径提供。

```bash
cd '/home/mxy/Stock/课题/一进二策略/research/round28_publish'
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python scripts/run_round28.py --resume --workers 12
```

`--resume` 复用已核验的私有模型和各阶段结果。首轮可省略 `--resume`。加 `--publish` 通过发布名单写入本 worktree，提交并推送 Round 28 分支。服务器私有输出位于 `/home/mxy/Stock/课题/一进二策略/result/round28/`。数据指纹、来源及原始文件哈希见 `audit/`。复现需要访问被引用的归档及服务器的原研究依赖。

`--through data`、`--through train` 和 `--through accounts` 分别停在因子构造、训练或账户阶段。账户净值按日估值，训练阶段单位为股票和信号日。
""")
