"""Render the development comparison and pre-authorized holdout results."""

from study51 import OUT, LOCK, read, sha, check
import pandas as pd


def table(header, rows):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in [header, ["---"] + ["---:"] * (len(header) - 1)] + list(rows)
    )


def label(code):
    return (
        code[0] + " " + code[-2:] + ("" if code[2:-3] == "BASE" else " + " + code[2:-3])
    )


def pct(x):
    return f"{x:.2%}"


def pp(x):
    return f"{x * 100:+.2f}"


def row(r):
    return [
        label(r.code),
        "原 90" if r.scenario == "original" else "十种子",
        pct(r.annual),
        f"{r.sharpe:.3f}",
        pct(r.dd),
        pct(r.ex1),
        pct(r.ex2),
        pct(r.ex3),
        f"{r.passed}/{r.accounts}",
    ]


def main():
    frozen = read(LOCK)
    for f, h in frozen["artifacts"].items():
        check(sha(OUT / f) == h, "lock")
    ranks = pd.DataFrame(frozen["ranking"])
    pairs = pd.DataFrame(frozen["matched_deltas"])
    s = pd.DataFrame(frozen["summary"])
    from lock51 import EXTRAS

    stages = ["archive", "domestic", "alternative", "new"] + EXTRAS
    corr = pd.concat(
        [
            pd.read_csv(OUT / (k + "_correlation.csv"), dtype={"left": str})
            for k in stages
            if (OUT / (k + "_correlation.csv")).exists()
        ]
    )
    n = corr.left.nunique()
    approved = frozen["approved"]
    ranks["factor"] = ranks.code.str[2:-3]
    diag = len(ranks[~ranks.clock])
    base = s[s.factor == "BASE"]
    selected = approved.copy()
    for p in ["A_BASE_P1", "A_BASE_P2", "B_BASE_P1", "B_BASE_P2"]:
        q = ranks[(ranks.parent == p) & ranks.clock]
        if len(q) and q.code.iloc[0] not in selected:
            selected.append(q.code.iloc[0])

    def stats(data):
        return table(
            [
                "配置",
                "口径",
                "年化",
                "Sharpe",
                "最大回撤",
                "去一",
                "去二",
                "去三",
                "达标账户",
            ],
            [row(t) for t in data.itertuples()],
        )

    def full(codes):
        return stats(pd.concat([s[s.code == c] for c in codes]))

    def gains(codes):
        rows = []
        for code in codes:
            for r in pairs[pairs.code == code].itertuples():
                reasons = {
                    "annual": "年化",
                    "dd": "回撤",
                    "sharpe": "Sharpe",
                    "passed": "达标数",
                    "ex3": "去三",
                }
                fail = "、".join(reasons[q] for q in r.failed.split(",") if q)
                rows.append(
                    [
                        label(code),
                        "原 90" if r.scenario == "original" else "十种子",
                        pp(r.delta_annual),
                        f"{r.delta_sharpe:+.3f}",
                        pp(r.delta_dd),
                        pp(r.delta_ex3),
                        f"{r.delta_passed:+d}",
                        fail or "通过",
                    ]
                )
        return table(
            [
                "组合",
                "口径",
                "年化差",
                "Sharpe 差",
                "回撤差",
                "去三差",
                "达标数差",
                "未过项",
            ],
            rows,
        )

    ok = ranks[ranks.clock]
    keep = int(ok.eligible.sum())
    outcome = (
        f"{len(approved)} 个获准进入历史留出段。"
        if approved
        else "没有组合获准进入历史留出段，2024 年以后的账户未运行。"
    )
    lead = f"2018–2023 年共评估 {n} 个第四因子。首批 114 个组合未能同时过关。追加的三批自建因子中有 {frozen['screen_only_paths']} 个组合止步十种子检验。共 {len(ranks)} 个四因子组合和 4 个原始底座完成两种口径。{len(ok)} 个组合符合时点准入条件，其中原 90 账户口径通过 {int(ok.original_pass.sum())} 个，十种子口径通过 {int(ok.ten_pass.sum())} 个，两者同时通过 {keep} 个。{outcome}"
    heading = "第 51 轮 · 三因子底座的第四项增量"
    title = "# " + heading + "\n\n" + lead
    note = "差值均为加法组合减对应底座。收益和回撤差用百分点表示，回撤差为正代表回撤收窄。去三指逐账户剔除收益最高的三个自然年后，剩余年份收益的几何年化。"
    summary = "\n\n".join(
        [
            title,
            "## 四个底座",
            stats(base),
            "## 每个底座排名最高的时点合格组合及全部获准项",
            gains(selected),
            note,
        ]
    )
    hold = "未打开 2024-01-01 至 2026-07-24 的历史留出段。"
    if approved:
        hold = (OUT / "HOLDOUT.md").read_text().strip()
    summary += "\n\n## 留出检验\n\n" + hold
    f = pd.read_csv(OUT / "by_factor.csv", dtype={"factor": str})
    ftab = table(
        [
            "候选",
            "组合数",
            "原 90 通过",
            "十种子通过",
            "可晋级",
            "年化差中位",
            "Sharpe 差中位",
            "去三差中位",
        ],
        [
            [
                r.factor,
                r.tested,
                r.passes90,
                r.passes10,
                r.both if r.clock else "仅诊断",
                pp(r.median_min_delta_annual),
                f"{r.median_min_delta_sharpe:+.3f}",
                pp(r.median_min_delta_ex3),
            ]
            for r in f.itertuples()
        ],
    )
    filt = corr[~corr.eligible]
    excluded = table(
        ["因子", "底座", "相关最高项", "日均相关"],
        [
            [
                k,
                b,
                t.iloc[t.mean_spearman.abs().argmax()].right,
                f"{t.mean_spearman.abs().max():.5f}",
            ]
            for (k, b), t in filt.groupby(["left", "base"])
        ],
    )
    alt = read(OUT / "alternative_receipt.json")
    alt_rows = []
    formulas = {
        "lhb_net_buy_ratio": "单日榜净买入额 / 当日成交额",
        "lhb_inst_net_ratio": "上榜机构净买入额 / 当日成交额",
        "lhb_buy1_conc": "最大买入席位金额 / 前五买入额合计",
        "margin_net_buy_ratio": "沪市融资买入减实际偿还 / 当日成交额",
        "margin_bal_chg_5d": "融资余额 / 五个交易日前余额 − 1",
    }
    for k, name in formulas.items():
        count = alt["counts"].get(k, 0)
        tag = (
            ("准入" if alt["verified"].get(k) else "仅诊断")
            if count
            else "DATA_UNAVAILABLE"
        )
        alt_rows.append([k, name, f"{count:,}", pct(count / 49946), tag])
    aset = table(["因子", "定义", "有值样本", "覆盖率", "用途"], alt_rows)
    report = (
        summary
        + f"""

## 结果的适用范围

A 组为 F02 尾盘连续封板、F15 开板次数与 F18 行业首封顺序。B 组保留 F02 和 F15，第三列为已冻结的 F20。P1 与 P2 各自在两组上成对检验。每次只追加一列，未引入次日开盘缺口、择时或仓位规则。所有比较均针对同一底座和参数。

开发区间为 2018-01-02 至 2023-12-29，1,457 个交易日、49,946 个事件。末日只用于账户估值。每年使用前三个自然年且在当年元旦前已退出的训练样本，2015–2017 只作预热。13 个宽截面因子从 2018 年才有值，因此涉及它们的 52 个组合在 2018 年沿用相同底座排名。该年不提供独立增量证据。

## 候选与底座的收益特征

以下按两个口径中较小的增量排序，依次比较去三、Sharpe、年化，最后用编号确定并列次序。每个底座展示一项，未获准的行只用于解释开发期表现。

{full(selected)}

### 按因子汇总

每列先取该配置两种口径中较小的差，再取不同底座与参数下的中位数。通过数只看相应口径的收益和稳健性条件，可晋级数还要求时点合格且两个口径全部满足条件。

{ftab}

### 相关性筛选

在有至少三只共同有效股票且双方不为常量的日期，按日对共同样本做 Spearman 秩相关。先逐日求相关系数再取均值，对三列的最大绝对值要求严格小于 0.45。以下配对被排除。

{excluded}

## 新增数据与时点

{aset}

龙虎榜按单日榜匹配。即使交易日吻合，当前下载的历史明细仍无法证明逐日首发版本。未匹配事件保持缺失，不能推断净买入为零。两融以交易所日档为准，深市明细缺少直接披露的偿还额，净买指标只覆盖沪市。余额变化以交易所日历计数。两类信号都不使用次日成交数据。{diag} 个配置仅供时点诊断。

[上交所披露规则](https://www.sse.com.cn/services/tradingservice/margin/rules/c/c_20150912_3987306.shtml)与[深交所公开说明](https://investor.szse.cn/knowledge/stock/margin/t20190724_568897.html)支持前一日融资买入和余额的盘前披露口径。历史下载没有逐日首版快照，不能据此推定每条记录的首次入库时间。具体差异和覆盖见[来源核对](alt51_audit.json)。

## 账户与判定

账户初始资金 30 万元，每日排名前三，单个目标预算为净值的 40% / 3，沿用相同的轮动、买卖、停牌、涨跌停、佣金下限及税费处理。P1 与 P2 使用相同的候选集和训练标签。原口径为 3 组各 50 个模型的日内平均排名，每组 30 条配对的同分打散路径。十种子对照固定取前 10 个模型的平均排名，按证券代码打破平局，每组仅一个账户。

年化按首末净值和自然日数计算，Sharpe 使用净值日收益、零无风险利率与 252 个交易日，回撤按逐日历史峰值计算。先对各账户计算再取算术平均，逐年收益为连续持仓下的自然年收益。去一、去二、去三依次剔除最佳的一个、两个、三个自然年。单账户须最大回撤不低于 −35% 且去三年化高于 10% 才计为达标。

晋级要求两种口径的年化、Sharpe、去三年化均严格高于对应底座，最大回撤恶化不超过 1 个百分点，达标数各自不下降。父子都为 0 个达标也能满足达标数不下降，因此须同时看绝对达标水平。不同账户共享训练样本和行情，不能视作独立重复实验。候选之间也有相关性。多项比较以及历史区间曾被观察会放大偶然胜出概率，历史留出结果不能替代新增交易日的前瞻验证。

全口径结果含 {frozen["development_accounts"]:,} 条账户路径，另有 {frozen["screen_only_paths"]} 条[十种子未过关路径](screened_out.csv)。全口径的十种子另行以标准调度复核持仓名单、净值、成交、费用与拒单。未改变生产配置。

## 完整结果

- [逐组合年度表现与去一至去三](summary.csv) · [逐项门槛与配对增量](comparisons.csv) · [开发期排名](ranking.csv)
- [年度与账户配对差](paired_effects.csv) · [十种子前三名变动](ten_seed_picks.csv) · [因子汇总](by_factor.csv)
- [预注册方案](protocol.json) · [开发期封存](development_lock.json) · [复现说明](../../core/round51/README.md)
"""
    )
    from findings51 import findings

    intro, more = findings()
    rest = report.split("\n\n", 1)[1]
    (OUT / "ROUND51_RESEARCH_REPORT.md").write_text(
        intro + "\n" + more + "\n## 首轮研究 · 将第四项直接加入排序树\n\n" + rest
    )
    (OUT / "WEEKLY_BRIEF_SUMMARY.md").write_text(
        intro + "\n\n[完整研究与逐年表现](ROUND51_RESEARCH_REPORT.md)\n"
    )


if __name__ == "__main__":
    main()
