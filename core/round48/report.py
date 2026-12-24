"""Generate a decision from the committed development lock, without accessing any additional sessions."""

import pandas as pd
from .contract import REF, OUT, FLAGS, load, check, freeze, sha
from .audit import committed


def main():
    lock = load(OUT / "development_lock.json")
    rev = committed()
    check(sha(OUT / "accounts.csv") == lock["results_sha256"], "ledger drift")
    records = pd.read_csv(OUT / "accounts.csv", float_precision="round_trip")
    ref = records[records.seed.eq(0)].copy()
    f11 = pd.read_csv(OUT / "prior_dev.csv").query("code=='F11_rawF_open'")
    rows = pd.concat([ref, f11], ignore_index=True)
    annual = rows[rows.period.ne("dev")].pivot(
        index="period", columns="code", values="net_return"
    )
    met = rows[rows.period.eq("dev")].set_index("code")
    candidates = {c["code"]: c for c in lock["candidates"]}
    short = {
        REF: "R7",
        "F11_rawF_open": "F11",
        **{k: "C" + str(i) for i, k in enumerate(candidates, 1)},
    }
    seq = [REF, "F11_rawF_open", *[k for k, v in candidates.items() if "checks" in v]]
    exported = []
    report = [
        "# Round 48 · Five 模型的分钟因子替换",
        "",
        "**保留 R7。** 七个输入中，仅触板前成交额突增通过预筛。它连续六年有正残差相关，但两种替换均降低开发期 Sharpe。开箱名单为空，未运行后续账户。",
        "",
        "唯一基准为 R7_FS01122_DUAL90_10_CLEAN。Ten 的 13 列和预测固定，权重 90%。Five 权重 10%，替换后仍为 14 列。原有风险系数按新排序重算，阈值、执行器、双账户配置和 ROUND7_FLAT_5BP 费用保持不变。",
        "",
        "## 开发期账户",
        "",
        "2018 年 1 月 2 日至 2023 年 12 月 29 日共 1,457 个交易日。连续账户由 30 万元起步。年度胜负基于各年重新以 30 万元空仓启动的独立账户。F11 沿用此前固定的开板次数替换方案，仅截取相同区间用于比较。",
        "",
        "| 方案 | Sharpe | 年化 | 最大回撤 | 期末资产（元） | 已平仓 | 胜率 | 年度胜/负/平 | 置换排名 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for code in seq:
        m = met.loc[code]
        d = annual[code] - annual[REF]
        wlt = (
            f"{sum(d > 1e-12)}/{sum(d < -1e-12)}/{sum(d.abs() <= 1e-12)}"
            if code != REF
            else "—"
        )
        rank = candidates.get(code, {}).get("rank")
        exported.append(
            dict(
                code=code,
                sharpe=m.sharpe,
                cagr=m.cagr,
                max_drawdown=-m.max_dd,
                net_return=m.net_return,
                annual_wlt=wlt,
                permutation_rank=rank,
                decision=candidates[code]["decision"] if code in candidates else "REFERENCE",
            )
        )
        report.append(
            f"| {short[code]} | {m.sharpe:.4f} | {m.cagr:.2%} | {-m.max_dd:.2%} | {m.nav:,.0f} | {m.trades:.0f} | {m.win_rate:.2%} | {wlt} | {str(rank) + '/51' if rank else '—'} |"
        )
    report += [
        "",
        "C1 从 Five 去掉五日涨幅，C2 去掉尾盘 15 分钟量比，均加入触板前成交额突增。外部输入只在三年有正残差相关，边界胜率 50.64%，C3 缺少合格输入。仅有一个因子过筛，C4 无法形成多列组合。后两项未做账户测试。",
        "",
        "### 按年现金重置的收益",
        "",
        "| 年份 | R7 | F11 | C1 | C2 |",
        "|---|---:|---:|---:|---:|",
    ]
    for year, m in annual.iterrows():
        report.append("| " + str(year) + " | " + " | ".join(f"{m[k]:+.2%}" for k in seq) + " |")
    report += [
        "",
        "## 从筛选到实际成交",
        "",
        "单因子胜率回答的是在原始排名第 2 与第 3 的两只股票之间，谁的短期标签更高。替换后重训改变了整棵树的分裂、两名入选者、风险系数及后续可用资金。下表按原生账户实际已平仓交易比较。",
        "",
        "| 方案 | 同日同名次换股 | 原股平均净收益 | 换入股平均净收益 | 仅 R7 成交及平均净收益 | 仅候选成交及平均净收益 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    cash = pd.read_csv(OUT / "completed_trades.csv")
    for code, b in cash.groupby("code"):
        m = b.set_index("group")
        a = m.loc["switched"]
        x = m.loc["R7_only"]
        y = m.loc["new_only"]
        report.append(
            f"| {short[code]} | {int(a.observations)} | {a.base_net:+.2%} | {a.new_net:+.2%} | {int(x.observations)} 笔，{x.base_net:+.2%} | {int(y.observations)} 笔，{y.new_net:+.2%} |"
        )
    report += [
        "",
        "C1 的配对换股平均收益有所提高，但仅 R7 成交的 13 笔平均盈利 3.91%，仅 C1 成交的 15 笔平均亏损 0.79%。C2 在第二名的 51 对换股中，原股平均盈利 1.35%，换入股平均亏损 0.23%。这些是按笔等权描述，不能直接相加为净值差。只在一边出现的交易也可能来自持仓路径差异。",
        "",
        "## 开发期单因子筛选",
        "",
        "方向先于回测固定。对原 14 列分别计算逐日共同样本 Spearman 相关，再取日均值的最大绝对值。残差用前三年成熟样本在 14 列截面秩上拟合投影，按年向前计算。外部列在 2018 年缺历史投影，留空并按未胜出处理。边界使用原始混合预测的第 2、3 名与 Five 成熟净收益标签比较。收益相同剔除，信号并列计半胜。",
        "",
        "| 字段 | 方向 | 有效覆盖 | 最大相关 | 残差 RankIC | 正年数 | 有效配对 | 方向胜率 | 入选 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    screen = pd.read_csv(OUT / "screen.csv")
    for _, m in screen.iterrows():
        report.append(
            f"| `{m['name']}` | {m.orientation:+} | {m.coverage:.2%} | {m.max_corr:.4f} | {m.residual_ic:+.4f} | {m.positive_years}/6 | {m.pairs} | {m.boundary:.2%} | {'是' if m['pass'] else '否'} |"
        )
    report += [
        "",
        "要求最大绝对相关低于 0.60，平均残差 RankIC 大于零且至少四年为正，边界胜率严格超过 51%。触板前成交额突增的有效配对为 808 对。触板前不足十分钟或分母为零的记录为空，原预测样本全部保留。正向单因子结果只适用于信号可计算的子集。",
        "",
        "### 六项自建指标",
        "",
        "首次触板取分钟最高价达到涨停价的时点，首次封板取分钟收盘价达到涨停价的时点。使用截至 15:00 可见的 240 根常规分钟线，午休不计入时长。",
        "",
        "| 字段 | 定义 |",
        "|---|---|",
        "| reseal_max_dd | 首封后分钟最低价相对涨停价的最大跌幅，包含分钟内回封 |",
        "| open_duration_ratio | 首封后收盘价低于涨停的分钟数 ÷ 首封后分钟数 |",
        "| reseal_vol_eff | 首封后未封住的分钟成交额 ÷ 首封前成交额 |",
        "| ignite_speed | 日内首次达到前收上方 3% 至首次触板的交易分钟数 |",
        "| pre_seal_vol_surge | 触板前十分钟成交额 ÷（触板前每分钟平均成交额 × 10） |",
        "| seal_vol_decay | 收盘前 30 分钟内封板成交量 ÷ 首封后前 30 分钟内封板成交量。尾盘首封可能导致窗口不足或重叠 |",
        "",
        "## 增量可信度",
        "",
        "同日置换仅打乱新列有效观测，保留缺失位置。每次重训 Five，固定 Ten，重算排序、风险和原生账户。实际值与 50 个置换值共同排名，同分从严。C1、C2 是两次研究假设检验，置换仅提供参照分布。",
        "",
        "| 方案 | ΔSharpe | 95% 区间 | Holm 校正 p | DSR | 置换单侧 p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in pd.read_csv(OUT / "development_inference.csv").itertuples():
        if r.code != REF:
            report.append(
                f"| {short[r.code]} | {r.delta_sharpe:+.4f} | [{r.delta_sharpe_low:+.4f}, {r.delta_sharpe_high:+.4f}] | {r.p_sharpe_holm:.4f} | {r.dsr:.4f} | {candidates[r.code]['p_randomization']:.4f} |"
            )
    report += [
        "",
        "每日净收益采用 20 日循环块、5,000 次成对抽样。Holm 与 DSR 按四个预登记名额保守计算。DSR 衡量绝对 Sharpe，不能证明跑赢 R7。单因子筛选和账户评价共用开发段，区间不能当作独立样本外证据。",
        "",
        "门槛采用两份约束的交集。相对 R7 的 Sharpe 增量至少为 0.03，独立年度至少胜四年，最大回撤不恶化，置换排名前 5/51，最多三项入围。即使采用回撤放宽 1 个百分点、排名前 8/51 的口径，两项均未达到 Sharpe 门槛。2024 年至 2026 年 7 月 24 日未运行本轮账户。2026 年 7 月 25 日及之后的数据也未用于评价。",
        "",
        "[预登记](protocol.json) · [输入核对](data_audit.json) · [候选定义](frozen_manifest.json) · [账户与置换](accounts.csv) · [逐年残差](annual_residual_rankic.csv) · [相关性](correlations.csv) · [覆盖率](coverage.csv) · [成交对比](slot_attribution.csv) · [开发锁](development_lock.json)",
    ]
    (OUT / "ROUND48_RESEARCH_REPORT.md").write_text("\n".join(report) + "\n")
    decision = dict(
        **FLAGS,
        baseline=lock["baseline"],
        decision="KEEP_R7",
        lock_commit=rev,
        admitted=[],
        opened=False,
        holdout_runs=0,
        holdout_status="NOT_OPENED",
        cost_stress="NOT_APPLICABLE_NO_ADMISSIONS",
        forward_observations=0,
        prior="F11_rawF_open remains a research reference only",
        candidates=lock["candidates"],
        comparison=exported,
    )
    freeze(OUT / "decision.json", decision)
    (OUT / "FINAL_DECISION.md").write_text(
        "# 结论\n\n**保留 R7。** C1 与 C2 在开发期的 Sharpe 均低于基准，止步开发期。C3 与 C4 没有足够合格输入。四项均未获准进入后续账户检验。\n\nF11 在相同阶段的 Sharpe 为 1.3072，相对 R7 提升 0.0204，独立年度三胜三负。仍属研究候选，等待新数据验证。\n\n[研究报告](ROUND48_RESEARCH_REPORT.md) · [裁决记录](decision.json)\n"
    )


if __name__ == "__main__":
    main()
