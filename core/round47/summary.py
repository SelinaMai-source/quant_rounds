"""Rebuild the aggregate research report and cost-matched comparisons."""
from report import *

def summary():
    audit=n.read(OUT/'audit.json'); assert audit['status']=='verified'
    t=labeled(pd.read_csv(OUT/'all_metrics.csv',keep_default_na=False)).set_index('code')
    p=pd.read_csv(OUT/'inference.csv')
    test=p[p.period=='stage1'].set_index('code')
    cost=labeled(pd.read_csv(OUT/'stress.csv',keep_default_na=False)).set_index('code')
    def show(ids,df=t,ci=False):
        lines=['| 删减位置和字段 | 接入方式 | Sharpe | 年化 | 最大回撤 | 胜/负/平 | 2026 收益 |'+(' Δ Sharpe 95% 区间 |' if ci else ''),
               '|---|---|---:|---:|---:|---:|---:|'+('---:|' if ci else '')]
        for key in ids:
            r=df.loc[key]
            side=r.side+' · '+r.factor if r.side!='—' else ('R7' if key==n.REF else '不删')
            val='—' if df is cost else r.wlt
            text=f'| {side} | {r["name"]} | {r.sharpe:.4f} | {r.cagr:.2%} | {r.maxdd:.2%} | {val} | {r.ret26:+.2%} |'
            if ci:
                s=test.loc[key]
                text+=f' [{s.delta_sharpe_low:+.3f}, {s.delta_sharpe_high:+.3f}] |' if key!=n.REF else ' — |'
            lines.append(text)
        return '\n'.join(lines)
    drop=t[(t.kind=='drop') & t.single]
    keep=drop[drop.k6single]
    cand=t[t.preserved]
    swap=t[t.swap]
    original=t[t.kind.eq('candidate')]
    leads=swap[swap.v7_all].sort_values('sharpe',ascending=False)
    top=lambda df,n=1:list(df.nlargest(n,'sharpe').index)
    def pick(df):return [top(df[df.method==k])[0] for k in PRE[1:]]
    rawids=list(dict.fromkeys(list(leads.index)+top(swap,5)))
    strict=swap[swap.v7_all & swap.add_all & swap.drop_all]
    assert (len(swap),len(cand),len(original))==(198,110,215)
    ext='F06_rawF_ext2'
    assert ext in leads.index
    diff=t.loc[ext].nav2-t.loc[n.REF].nav2
    def outcome(df):
        return f'{len(df)} | {df.v7_long.sum()} | {df.v7_both.sum()} | {df.v7_all.sum()} | {df.add_all.sum()} | {df.drop_all.sum()} |'
    cids=list(dict.fromkeys([n.REF,'full_ores','F01_ores','F06_drop','full_rawF_ext2',*leads.index,*list(cost[cost.v7_both].index)]))
    out=f"""# Round 47 · R7 删因子和替换实验

**R7 继续作为基准。** 完全移除任何一个原有字段，2018–2025 年的 Sharpe 和年化都会下降。只改权重 10% 的 Five 模型，有少量改善机会。仅删字段时，可以优先观察 Five 的尾盘 15 分钟量比。直接替换时，最值得观察的是在 Five 用开板次数替换五日价格变化，Ten 保留原样。

[完整 Excel 对照表](R47_因子删减与替换.xlsx) · [506 组明细](all_metrics.csv) · [配对检验](inference.csv) · [额外买入成本](stress.csv)

## 最值得复核的一换一

保留 R37 的六个核心字段时，198 种同模型替换方案中，仅有一组在长期 Sharpe、年化、最大回撤和 2026 同期收益四项上同时胜过以下三个对照。实验编号为 `F11_rawF_open`。替换时从 Five 去掉 `g1_ret_5`，加入 `fb_open_count` 重训。Ten 仍保留五日价格变化。此处是原始开板次数直接入模，R45 的开板次数残差另列比较。下表区间按每组相对 R7 的 Sharpe 差计算，2026 年收益均截至 7 月 24 日。

{show([n.REF,'F11_drop','full_rawF_open','F11_rawF_open','full_ores'],ci=True)}

相对 R7，替换组的年化提高 1.44 个百分点，回撤收窄 3.74 个百分点，2026 年同期多赚 {t.loc['F11_rawF_open'].nav2-t.loc[n.REF].nav2:,.2f} 元。原费率下，2018–2025 年有 156 天的风控前 Top2 成员或顺序变化，5 天仓位倍率变化。2026 年相应为 11 天和 0 天。与 R45 残差方案相比，替换组回撤较小，但两个阶段的收益都低一些。

独立年度中，替换组赢在 2020、2022、2023、2024 年，最差为 2019 年，落后 8.22 个百分点。八年 Sharpe 差的 95% 区间跨过零。建议作为跟踪对象，保留 R7 正式配置。

## 一、单删时，位置比字段名称更重要

两头权重为 Ten 90% 和 Five 10%。Five 有 14 列，Ten 共享其中 13 列，只有成交额对数为 Five 独有。40 组逐项删除包含仅 Five 的 14 组、仅 Ten 的 13 组和双头同删的 13 组。共有 5 组 Sharpe 提高、2 组年化提高、11 组回撤收窄、6 组 2026 收益提高。各项计数会重叠，单删组中没有四项同时变好的方案。

{show([n.REF,'F06_drop','T06_drop','B06_drop','F02_drop','BK6_drop'])}

沿用 R37 的 K6 定义，保留日内价量相关、尾盘连续封板时长占比、尾盘 30 分钟成交额占比、大单和散户净流入占比、次日开盘缺口。只动其余 8 项，共 {len(keep)} 种删法。仅 Five 删除尾盘 15 分钟量比同时提高长期 Sharpe、年化并缩小回撤。2026 年同期少赚 {t.loc[n.REF].nav2-t.loc['F06_drop'].nav2:,.0f} 元。两头一并删除时，2026 收益降至 {t.loc['B06_drop'].ret26:.2%}。

### 每个字段从所有使用位置移除后的结果

{show([n.REF,*list(drop[drop.whole].sort_values('cagr',ascending=False).index)])}

完全删除的 14 项都损失长期收益，但有两项回撤改善，两项 2026 收益提高。删除开盘缺口仅取消其模型输入，准入过滤和风控按原规则保留。所有删减都保留原样本的完整性要求，无法据此推断停采某字段后的表现。

## 二、历史轮次已做过什么

- R36 已做过 40 种逐项删减，并分析过分组、交互、置换和 SHAP。本次用重算风控的路径复核，重新生成独立年度账户。
- R37 做了 72 种核心池精简。八年 Sharpe 和年化均未超过完整 R7。
- R38 有 42 组在部分或全部模型只留 K6 后补其他因子的实验，其中 17 组比对应精简版同时提高 Sharpe 与年化，0 组两项超过完整 R7。未覆盖本表五个候选的接法。
- R39 做了 42 组按状态动态删减，7 组年化提高，都只调整 Five。动态切换和固定删列回答的问题不同。
- [R45](../round45/ROUND45_RESEARCH_REPORT.md) 和 [R46](../round46/ROUND46_RESEARCH_REPORT.md) 的第三头由七列减到两列，原 R7 两头保留完整输入。五个原候选均未删除 R7 输入。

[历史账本统一截止日结果](earlier.csv) · [两阶段净值核对](verified_history.csv) · [年度核对](verified_resets.csv)

## 三、删后补入，和谁比

长期两项指 2018–2025 年 Sharpe 和年化均提高。第三项是 2026 同期收益提高。第四项是长期最大回撤收窄。胜负平单独展示。后三列分别使用完整基准、仅加同一信号、仅执行同一删减作对照。严格按未四舍五入值比较，持平不计改善。

| 试验范围 | 组数 | 较 R7 长期两项 | 再加 2026 | 较 R7 四项 | 较只加四项 | 较只删四项 |
|---|---:|---:|---:|---:|---:|---:|
| 保留 K6，逐项删后按原候选接入 | {outcome(cand)}
| 保留 K6，直接在原位置的模型中补一项 | {outcome(swap)}
| 全部删减方式搭配五个原候选 | {outcome(original)}

前两行重叠 8 组，即 Five 直接换成五日均换手。第三行包含第一行。原候选中，开板次数在两个模型分别计算残差，HHI 在 Five 计算残差，五日均换手直接补入 Five。HF 七列、两列均为单独训练的第三模型，按原 5% 和 3% 权重融合。残差投影只使用删减后保留的列。

### 保留 K6，按原候选接入

每类展示长期 Sharpe 最高的一组。2026 收益未参与本表的排序。

{show([n.REF,*pick(cand)],ci=True)}

110 组保留 K6 的单删加候选方案中，有 {int(cand.add_long.sum())} 组的长期 Sharpe 和年化同时高于对应的未删候选，{int(cand.add_all.sum())} 组相对原候选四项都改善。删除尾盘 15 分钟量比再叠加 HHI 收窄了回撤，但相对只删该字段，年化从 51.84% 降到 51.74%，2026 收益从 7.40% 降到 6.63%。

### 保留 K6，在同一模型中用一个新字段替换一个旧字段

22 种单删分别测试 9 个不同的原始字段。这里直接把新列加入被删减的模型重训。双头同删时同时补回，列数保持不变。下表收录较 R7 四项均改善的方案及本组长期 Sharpe 前五。

{show([n.REF,*rawids],ci=True)}

{len(leads)} 组相对 R7 四项均改善。其中有 {len(strict)} 组也同时在四项上胜过对应的只删、只加对照，即上文的五日价格变化换开板次数。另一组使用外部分钟因子二替换 Five 中的尾盘 15 分钟量比。该因子属于 R45 七列中的一列，未进入 R46 的两列模型。

{show([n.REF,'F06_drop','full_rawF_ext2',ext])}

按 30 万元本金计算，替换组 2026 年比完整 R7 多 {diff:,.2f} 元，最大回撤为 {t.loc[ext].dd26:.2%}，同期 R7 为 {t.loc[n.REF].dd26:.2%}。八年独立账户中最差的相对年份是 2025 年，少赚 21.48 个百分点。只删不补的八年 Sharpe 和年化仍高于该替换组。

### 允许 Five 少用一个核心字段，Ten 仍保留

{show([n.REF,'full_ores','F01_ores','full_hf7','F01_hf7','full_hf2','F02_hf2'],ci=True)}

- 删 Five 日内价量相关再叠加开板次数残差，四项超过 R7，独立年度只赢三年。2025 年的年度重置收益比 R7 高 {100*(t.loc['F01_ores'].y2025-t.loc[n.REF].y2025):.2f} 个百分点，八年相对收益中位数为 {t.loc['F01_ores'].median_pp:.2f} 个百分点。2026 收益比原开板次数残差低 6.71 个百分点。
- 删同一列再加七因子 HF 的八年 Sharpe 和年化最高，年度 7 胜 1 负，2026 略亏。删 Five 尾盘连续封板时长再接两因子 HF，八年 6 胜 2 负，2026 仍低于 R7。两者相对各自原候选均有改善，但没有在同期收益上超过 R7。

## 四、额外买入成本与可信度

在原成本上增加 20 个基点的买入成本，复测长期两项和 2026 收益均超过 R7 的配置、对应只删与只加对照及主要参照组。以下节选对比。压力测试只计算两个连续阶段，未再逐年重置。

{show(cids,cost)}

额外成本下，五日价格变化换开板次数的年化为 {cost.loc['F11_rawF_open'].cagr:.2%}，同期 R7 为 {cost.loc[n.REF].cagr:.2%}。2026 年该组收益 {cost.loc['F11_rawF_open'].ret26:+.2%}，同成本 R7 为 {cost.loc[n.REF].ret26:+.2%}。外部分钟因子二替换组为 {cost.loc[ext].ret26:+.2%}。两项直接替换的四项指标仍高于同成本 R7。

本轮登记 32 组不删对照、43 组只删或精简、215 组按原候选接入和 216 组额外直接替换，共 506 个配置。原费率下每个配置各有 10 个账户，包含两阶段及八个年度重置。另有 {audit['verified_native_receipts']-5060} 份高成本账本。逐日核对 R7、五个原候选和 43 个删减对照，共 98 条历史阶段路径；R7 和五个原候选的 48 条独立年度路径也全部一致。

Sharpe 取零利率，日收益包含起始现金日，样本标准差按 252 日年化。年化按实际日历天数与 365.25 天计算。2026 年只计截至 7 月 24 日的实际收益，共 134 个估值日。每个阶段及独立年度均从 30 万元空仓开始，期末剩余持仓按原生账本估值。两阶段相互独立。

采用此前 R7 的预测与训练样本，按前三个日历年已成熟标签滚动训练，沿用五个种子，全量行列采样。次日开盘缺口至少为 −1%，固定原风控阈值，按新排名重算 clean_risk。原生 Top2 预算为 30% 和 10%。两个外部只读字段自 2018 年才有数据，2018 年预测使用的 2015–2017 训练窗学不到这两列的信息。

配对比较按 20 日循环区块抽样 5,000 次，区间为每个方案相对 R7 的 Sharpe 差的 95% 区间。日对数增长差采用 HAC(20) 单侧检验，每项指标分别对两个阶段合计 1,010 个比较做 Holm 校正。校正后增长与 Sharpe 的最小 p 值分别为 {audit['min_holm']:.3f}、{audit['min_sharpe_holm']:.3f}。本轮未计入历轮全部试错。历史区间和 2026 数据均已被多次观察，不能视为独立盲测。

[实验登记](registry.csv) · [冻结参数](frozen_manifest.json) · [训练核验](training.json) · [账本核验](audit.json) · [复算入口](../../core/round47/run.sh)
"""
    (OUT/'ROUND47_RESEARCH_REPORT.md').write_text(out.replace('；','。'))
if __name__=='__main__':summary()
