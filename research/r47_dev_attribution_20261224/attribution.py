"""Paired attribution of existing standard-cost accounts over 2018–2023 only."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("RESEARCH_DATA_ROOT", HERE.parents[3])).resolve()
ROOT = (
    Path(
        os.environ.get("ROUND47_OUTPUT", PROJECT / "new_rounds/round47/result/round47")
    ).resolve()
    / "private/accounts/daily"
)
YEARS = tuple(range(2018, 2024))
LOWER = datetime(2018, 1, 1)
UPPER = datetime(2023, 12, 31)
COLUMNS = ["trade_date", "daily_return", "total_asset"]
INITIAL = 300000.0
N = 1457
BLOCK, DRAWS, SEED = 20, 5000, 44017
TIE = 1e-12
BASE = "R7_REF"


@dataclass(frozen=True)
class Family:
    name: str
    removed: str
    extra: str
    minus: str
    plus: str
    both: str

    @property
    def codes(self):
        return (BASE, self.minus, self.plus, self.both)


# Fixed comparisons. C is the deletion arm of B, not an independent 2 x 2 design.
FAMILIES = (
    Family("A", "五日涨幅", "开板次数加入 Five", "F11_drop", "full_rawF_open", "F11_rawF_open"),
    Family(
        "B",
        "尾盘 15 分钟量比",
        "每触板分钟的午后成交占比加入 Five",
        "F06_drop",
        "full_rawF_ext2",
        "F06_rawF_ext2",
    ),
    Family("E", "分钟价量相关性", "独立七因子日内排序占 5%", "F01_drop", "full_hf7", "F01_hf7"),
    Family(
        "F", "尾盘连续封板比例", "独立两因子日内排序占 3%", "F02_drop", "full_hf2", "F02_hf2"
    ),
)
CODES = tuple(dict.fromkeys(c for row in FAMILIES for c in row.codes))
# Columns are baseline, deletion, addition, both. Preserve display order.
TERMS = {
    "joint_vs_base": ("组合相对基准", [-1, 0, 0, 1]),
    "delete_vs_base": ("仅删相对基准", [-1, 1, 0, 0]),
    "add_vs_base": ("仅加相对基准", [-1, 0, 1, 0]),
    "add_given_delete": ("删后再加", [0, -1, 0, 1]),
    "delete_given_add": ("加后再删", [0, 0, -1, 1]),
    "interaction": ("交互", [1, -1, -1, 1]),
}
W = np.array([v[1] for v in TERMS.values()], dtype=float).T


def check(ok, message):
    if not ok:
        raise ValueError(message)


def datestr(date):
    return date.strftime("%Y-%m-%d")


def read_slice(code, year):
    check(code in CODES and (year is None or year in YEARS), "Unknown account or date range")
    interval = "stage1" if year is None else f"reset_{year}"
    path = ROOT / interval / "S0" / f"{code}.parquet"
    check(path.resolve().is_relative_to(ROOT.resolve()), "Account outside approved directory")
    lo = LOWER if year is None else datetime(year, 1, 1)
    hi = UPPER if year is None else datetime(year, 12, 31)
    # Projection and both predicates are always passed to the scanner itself.
    tab = pq.read_table(
        path,
        columns=COLUMNS,
        partitioning=None,
        pre_buffer=False,
        use_threads=False,
        filters=[("trade_date", ">=", lo), ("trade_date", "<=", hi)],
    )
    frame = tab.to_pandas(ignore_metadata=True).set_index("trade_date")
    dates = frame.index
    check(dates.is_unique and dates.is_monotonic_increasing and len(frame) > 200, "Bad dates")
    check(
        dates[0] >= lo and dates[-1] <= hi and dates.equals(dates.normalize()),
        "Date outside scope",
    )
    check(dates.tz is None and not dates.hasnans, "Expected local session dates")
    if year is None:
        check(
            len(frame) == N
            and datestr(dates[0]) == "2018-01-02"
            and datestr(dates[-1]) == "2023-12-29",
            "Unexpected calendar",
        )
    r = frame.daily_return.to_numpy(dtype="<f8")
    v = frame.total_asset.to_numpy(dtype="<f8")
    check(
        np.isfinite(frame.to_numpy()).all() and (v > 0).all() and (r > -1).all(),
        "Invalid daily record",
    )
    check(r[0] == 0 and v[0] == INITIAL, "Not a fresh start")
    np.testing.assert_allclose(r[1:], v[1:] / v[:-1] - 1, atol=1e-12, rtol=0)
    log_r = np.log1p(r)
    np.testing.assert_allclose(log_r.sum(), np.log(v[-1] / INITIAL), atol=1e-11, rtol=0)
    digest = sha256()
    for array in (dates.to_numpy(dtype="datetime64[ns]").astype("<i8"), r, v):
        digest.update(array.tobytes(order="C"))
    audit = dict(
        code=code,
        interval=interval,
        fee="S0",
        rows=len(frame),
        date_min=datestr(dates[0]),
        date_max=datestr(dates[-1]),
        first_asset=v[0],
        slice_sha256=digest.hexdigest(),
    )
    return pd.Series(log_r, index=dates, name=code), audit


def load():
    audit, resets, daily = [], {}, {}
    for year in (None,) + YEARS:
        parts = []
        for c in CODES:
            series, entry = read_slice(c, year)
            if parts:
                check(series.index.equals(parts[0].index), "Account calendar mismatch")
            audit.append(entry)
            parts.append(series)
        joint = pd.concat(parts, axis=1)
        if year is None:
            daily = joint
        else:
            check(
                joint.index.equals(daily.index[daily.index.year == year]),
                "Independent dates disagree",
            )
            resets[year] = joint
    check(len(audit) == 91 and len(CODES) == 13, "Incomplete design")
    np.testing.assert_allclose(
        daily.loc["2018"].to_numpy(), resets[2018].to_numpy(), atol=1e-12, rtol=0
    )
    return daily, resets, pd.DataFrame(audit)


def project(a):
    z = a @ W
    np.testing.assert_allclose(z[..., 0], z[..., 1] + z[..., 2] + z[..., 5], rtol=0, atol=1e-13)
    np.testing.assert_allclose(z[..., 0], z[..., 1] + z[..., 3], rtol=0, atol=1e-13)
    np.testing.assert_allclose(z[..., 0], z[..., 2] + z[..., 4], rtol=0, atol=1e-13)
    return z


def paired_bootstrap(x):
    """One draw of blocks applies to every account contrast. Unit is daily log bp."""
    n, k = x.shape
    rng = np.random.default_rng(SEED)
    starts = rng.integers(n, size=(DRAWS, (n + BLOCK - 1) // BLOCK))
    # Resample dates identically across all columns and truncate only the last block.
    out = np.empty((DRAWS, k))
    for off in range(0, DRAWS, 100):
        selection = starts[off : off + 100]
        inds = (selection[:, :, None] + np.arange(BLOCK)).reshape(len(selection), -1)[:, :n] % n
        out[off : off + len(inds)] = x[inds].mean(axis=1) * 1e4
    point = x.mean(axis=0) * 1e4
    p = (1 + (np.abs(out - point) >= np.abs(point)).sum(axis=0)) / (DRAWS + 1)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(k, 0, -1)))
    return np.quantile(out, [0.025, 0.975], axis=0), p, adjusted


def counts(x):
    return int((x > TIE).sum()), int((x < -TIE).sum()), int((np.abs(x) <= TIE).sum())


def stats(x):
    r = np.expm1(x)
    wealth = np.exp(np.r_[0.0, np.cumsum(x)])
    return dict(
        days=len(x),
        growth=wealth[-1] - 1,
        max_drawdown=np.min(wealth / np.maximum.accumulate(wealth) - 1),
        sharpe=np.mean(r) / np.std(r, ddof=1) * np.sqrt(252),
    )


def account_table(daily, resets):
    records = []
    for c in CODES:
        records.append(dict(code=c, interval="development", **stats(daily[c].to_numpy())))
        for y in YEARS:
            records.append(
                dict(code=c, interval=f"carry_{y}", **stats(daily[c].loc[str(y)].to_numpy()))
            )
            records.append(
                dict(code=c, interval=f"reset_{y}", **stats(resets[y][c].to_numpy()))
            )
    return pd.DataFrame(records)


def compute(daily, resets):
    summaries, yearly = [], []
    x = np.hstack([project(daily[list(g.codes)].to_numpy()) for g in FAMILIES])
    ci, p, adjusted = paired_bootstrap(x)
    for group_no, group in enumerate(FAMILIES):
        block = x[:, group_no * len(TERMS) : (group_no + 1) * len(TERMS)]
        carry = np.vstack([block[daily.index.year == y].sum(axis=0) for y in YEARS])
        fresh = np.vstack(
            [project(resets[y][list(group.codes)].to_numpy()).sum(axis=0) for y in YEARS]
        )
        np.testing.assert_allclose(block.sum(axis=0), carry.sum(axis=0), atol=1.0e-12, rtol=0)
        for i, term in enumerate(TERMS):
            dx = block[:, i]
            annual = carry[:, i]
            for y, a, b in zip(YEARS, annual, fresh[:, i], strict=True):
                yearly.append(
                    dict(
                        family=group.name,
                        term=term,
                        year=y,
                        carry_log=a,
                        reset_log=b,
                        carry_relative=np.expm1(a),
                        reset_relative=np.expm1(b),
                    )
                )
            best = YEARS[int(np.argmax(annual))]
            top = np.argsort(-dx, kind="stable")[:2]
            keep = np.ones(len(dx), dtype=bool)
            keep[top] = False
            pos, neg, zero = counts(dx)
            cw, cl, ct = counts(annual)
            rw, rl, rt = counts(fresh[:, i])
            low, high = ci[:, group_no * len(TERMS) + i]
            positive = dx[dx > TIE].sum()
            summaries.append(
                dict(
                    family=group.name,
                    term=term,
                    days=len(dx),
                    daily_log_bp=dx.mean() * 1e4,
                    ci_low_bp=low,
                    ci_high_bp=high,
                    p_two_sided=p[group_no * len(TERMS) + i],
                    p_holm_24=adjusted[group_no * len(TERMS) + i],
                    cumulative_log=dx.sum(),
                    relative=np.expm1(dx.sum()),
                    carry_wins=cw,
                    carry_losses=cl,
                    carry_ties=ct,
                    reset_wins=rw,
                    reset_losses=rl,
                    reset_ties=rt,
                    days_pos=pos,
                    days_neg=neg,
                    days_neutral=zero,
                    best_year=best,
                    best_year_relative=np.expm1(annual.max()),
                    omit_best_year=np.expm1(dx[daily.index.year != best].sum()),
                    top1_day=datestr(daily.index[top[0]]),
                    top1_log_bp=dx[top[0]] * 1e4,
                    top2_day=datestr(daily.index[top[1]]),
                    top2_log_bp=dx[top[1]] * 1e4,
                    share_top2_positive=dx[top].sum() / positive if positive > 0 else np.nan,
                    omit_top2=np.expm1(dx[keep].sum()),
                    omit_both=np.expm1(dx[keep & (daily.index.year != best)].sum()),
                )
            )
    summary = pd.DataFrame(summaries)
    year_table = pd.DataFrame(yearly)
    check(len(summary) == 24 and len(year_table) == 144, "Incomplete comparison")
    check((summary.top2_log_bp > 0).all(), "Expected positive contribution dates")
    return summary, year_table


def number(value, digits=3):
    return format(value, f"+.{digits}f").replace("-", "−")


def pct(x):
    return f"{number(100 * x, 2)}%"


def table(headings, rows):
    def fmt(r):
        check(len(r) == len(headings), "Table shape")
        return "| " + " | ".join(map(str, r)) + " |"

    return "\n".join(
        [fmt(headings), fmt(["---"] + ["---:"] * (len(headings) - 1)), *[fmt(r) for r in rows]]
    )


def wl(r, prefix):
    return "/".join(str(int(r[prefix + "_" + k])) for k in ("wins", "losses", "ties"))


def write_note(summary, yearly, account):
    data = summary.set_index(["family", "term"])
    z = account.loc[account.interval == "development"].set_index("code")
    lines = [
        "# 删减与补入因子的收益归因｜2018–2023 年",
        "**四组组合相对 R7 的日均对数收益差，单项 95% 区间均包含零。** 分开观察删减和补入后，部分组合的改善主要来自其中一步。对 24 个对比作 Holm 校正后，没有一项在 5% 水平上拒绝零差异。现有结果只描述历史账户，无法证明某项变更能稳定提高未来收益。",
        "## 比较范围",
        "固定使用 2018 年 1 月 2 日至 2023 年 12 月 29 日的 1,457 个估值日。每个组合均与现行基准 R7、仅删除、仅补入三组账户同时比较。四组共用同一基准，共 13 个连续账户和 78 个逐年独立起算账户，初始资金均为 30 万元。仅使用原标准成本下的日净收益与资产，无新训练或交易模拟。以下保持预先列出的顺序。",
        table(
            ["组合", "从 Five 删除", "另行补入", "综合评分权重"],
            [
                [
                    g.name,
                    g.removed,
                    g.extra,
                    "Ten 90%、Five 10%"
                    if g.name in "AB"
                    else (
                        "Ten 85%、Five 10%、日内 5%"
                        if g.name == "E"
                        else "Ten 87%、Five 10%、日内 3%"
                    ),
                ]
                for g in FAMILIES
            ],
        ),
        "B 组的仅删账户即 C。A 即 F11，指用开板次数替换 Five 的五日涨幅。所有组合中 Ten 仍保留相应原始输入。E、F 的仅加账户保留原有 Five 输入，按表中相同权重加入独立日内排序。原有样本完整性要求保持不变。",
        "Five 按首板后次日开盘至再下一交易日收盘的费后收益排序，Ten 则以持有至满足实际卖出条件的费后收益排序。E 的日内排序使用开板次数、首触后成交占比、收盘相对均价溢价、同行业首次封板排名、同行业连板支持、换手调整后的首触与低点间隔、每触板分钟的午后成交占比。F 只使用其中的开板次数和换手调整间隔。两者均沿用 Ten 的收益目标。",
        "## 四组变化各自说明了什么",
        "下表给出连续六年的相对增长，按两组期末资产之比减一计算。删后再加比较组合与仅删账户，加后再删比较组合与仅加账户。交互列衡量补入的相对效果随删除操作改变多少，采用增长倍数之比。各列百分数不能直接相加。",
        table(
            ["组合", "相对 R7", "仅删相对 R7", "仅加相对 R7", "删后再加", "加后再删", "交互"],
            [
                [g.name, *[pct(data.loc[(g.name, t), "relative"]) for t in TERMS]]
                for g in FAMILIES
            ],
        ),
        "**A　开板次数替换五日涨幅。** 两个单独改动相对基准均为负，合并后相对增长为 "
        + pct(data.loc[("A", "joint_vs_base"), "relative"])
        + "。组合最大回撤为 "
        + pct(z.loc[FAMILIES[0].both, "max_drawdown"])
        + "，R7 为 "
        + pct(z.loc[BASE, "max_drawdown"])
        + "。但剔除贡献最大的年份或两个估值日，累计相对增长都转负。回撤与增长需要分别评价。",
        "**B 与 C　尾盘量比和午后成交。** 单独删除尾盘量比的 C 相对 R7 增长为 "
        + pct(data.loc[("B", "delete_vs_base"), "relative"])
        + "。在此基础上补入午后成交因子，B 相对 C 的变化为 "
        + pct(data.loc[("B", "add_given_delete"), "relative"])
        + "。2018 年两组表现相同，随后五个独立起算年份中 B 仅两年超过 C。B 相对 R7 的收益不能全部归给午后成交因子。",
        "**E　七项日内及行业信号。** 固定已删除分钟价量相关性的 Five，再加入日内排序，相对仅删账户两种年度口径均为六年正。反向观察，在保留日内排序时再删除这项因子，两种年度口径均只赢三年。前一项对比的日均差为 "
        + number(data.loc[("E", "add_given_delete"), "daily_log_bp"], 4)
        + " 基点，单项区间不含零，但双侧 p 值由 "
        + f"{data.loc[('E', 'add_given_delete'), 'p_two_sided']:.4f}"
        + " 校正为 "
        + f"{data.loc[('E', 'add_given_delete'), 'p_holm_24']:.4f}"
        + "。组合相对 R7 的区间和交互项区间均跨零。",
        "**F　双因子日内排序。** 相对仅加账户，再删除尾盘连续封板比例的六年增量为 "
        + pct(data.loc[("F", "delete_given_add"), "relative"])
        + "。剔除这一对比贡献最大的年份后变为 "
        + pct(data.loc[("F", "delete_given_add"), "omit_best_year"])
        + "。日内信号效果和删减的额外贡献不宜混为一谈。",
        "## 相对 R7 的收益集中度",
        "连续账户保留实际持仓和资金变动。每一行单独识别正向对数收益差最大的年份、两个最大的估值日。列中的剔除是在既有收益序列上去掉对应项，不重新买卖，也不重置后续资金。估值日可能包含多笔交易、已有持仓重估及费用，不能直接当作信号日或单笔成交。两种剔除范围重叠时，合并剔除只扣一次。",
    ]
    main = [
        ("A", data.loc[("A", "joint_vs_base")]),
        ("B", data.loc[("B", "joint_vs_base")]),
        ("C", data.loc[("B", "delete_vs_base")]),
        ("E", data.loc[("E", "joint_vs_base")]),
        ("F", data.loc[("F", "joint_vs_base")]),
    ]
    lines += [
        table(
            [
                "方案",
                "六年相对增长",
                "最大贡献年",
                "剔除该年",
                "两大贡献日",
                "剔除两日",
                "合并剔除",
            ],
            [
                [
                    label,
                    pct(r.relative),
                    int(r.best_year),
                    pct(r.omit_best_year),
                    r.top1_day + "、" + r.top2_day,
                    pct(r.omit_top2),
                    pct(r.omit_both),
                ]
                for label, r in main
            ],
        ),
        "## 同日配对与年度一致性",
        "表中日均差和区间以对数收益的基点计，1 个基点为 0.01%。连续年度按原持仓从上年末起算，独立年度从当年首日现金起算。年度胜负平以该行的差额为准，对数差绝对值不超过 0.000000000001 计为平。交互项为正指删后补入的效果大于未删时补入的效果，不要求两种补入都盈利。",
    ]
    for g in FAMILIES:
        sub = data.loc[g.name]
        lines.extend(
            [
                "### " + g.name + "　" + g.extra,
                table(
                    [
                        "对比",
                        "日均差",
                        "95% 区间",
                        "连续胜/负/平",
                        "独立胜/负/平",
                        "原始 p",
                        "校正 p",
                    ],
                    [
                        [
                            TERMS[t][0],
                            number(r.daily_log_bp, 4),
                            f"[{number(r.ci_low_bp, 4)}, {number(r.ci_high_bp, 4)}]",
                            wl(r, "carry"),
                            wl(r, "reset"),
                            f"{r.p_two_sided:.4f}",
                            f"{r.p_holm_24:.4f}",
                        ]
                        for t, r in sub.iterrows()
                    ],
                ),
            ]
        )
    yr = yearly.set_index(["family", "term", "year"])
    lines.extend(
        [
            "## 各年相对 R7 的增长",
            "各单元内前者为连续持仓，后者为独立起算。数值为本方案当年增长倍数除以 R7 当年增长倍数再减一。与收益率直接相减所得的百分点有别。",
            table(
                ["年份", "A", "B", "C", "E", "F"],
                [
                    [
                        y,
                        *[
                            " / ".join(
                                pct(
                                    yr.loc[
                                        (
                                            "B" if k == "C" else k,
                                            "delete_vs_base" if k == "C" else "joint_vs_base",
                                            y,
                                        ),
                                        col,
                                    ]
                                )
                                for col in ("carry_relative", "reset_relative")
                            )
                            for k, _ in main
                        ],
                    ]
                    for y in YEARS
                ],
            ),
            "## 计算口径与证据边界",
            r"""以 $R,D,P,J$ 分别表示 R7、仅删、仅加、组合账户，$g_{i,t}=\ln(1+r_{i,t})$。相同估值日上，组合相对基准的对数增长差可拆为

$$
g_J-g_R=(g_D-g_R)+(g_P-g_R)+(g_J-g_D-g_P+g_R).
$$

末项为交互。删后再加等于 $g_J-g_D$，加后再删等于 $g_J-g_P$。对任一日差序列 $d_t$，表内相对增长为 $\exp(\sum_t d_t)-1$。只有对数差可按上式逐项相加。""",
            "每次在 1,457 个共同估值日中随机选取起点，抽取连续 20 个估值日，允许从期末循环到期初。重复抽块至满原样本长度，截去最后一块多余部分。所有对比共用同一批抽样日期，随机种子 44017。共 5,000 次，以日均差的 2.5% 和 97.5% 分位数形成单项区间。双侧检验比较居中重抽均值的绝对值与原均值绝对值，分子分母均加一。Holm 校正涵盖四组各六项对比，未涵盖此前的筛选次数。",
            "这些组合来自已经反复比较的历史方案，入选过程用到了开发期以外的信息。原基准的仓位门槛也使用过 2018–2021 年。把原账户截到 2023 年末，无法恢复当时尚未看到结果的研究条件。B 的午后成交因子、E 的两项时间与成交因子、F 的换手调整间隔在 2018 年以前缺少可用历史，首年无法从这些输入学习，2021 年才首次具备完整三年输入历史。",
            "已有账户按各自排序执行同样的仓位规则。归因同时包含入选股票、排名、实际仓位、资金占用与费用的变化，并不识别某个原始因子的因果影响。只比较标准费用，不涵盖排队、延迟和成本压力情景。本研究不变更正式基准。",
            "## 复核资料",
            table(
                ["组别", "仅删账户", "仅加账户", "组合账户"],
                [[g.name, g.minus, g.plus, g.both] for g in FAMILIES],
            ),
            "共用基准为 R7_REF。使用 Python 3.10 及以上、NumPy、pandas 和 PyArrow，在本目录运行 python -B attribution.py 即可重建本说明与以下表格。需要原始日账户保留既有相对目录结构。",
            "- [读取范围](input_audit.csv) 记录各切片行数、首末日期和初始资产。读取时仅投影估值日、日净收益和总资产三列，同时传入日期上下界。摘要按日期纳秒小端整数、日收益及总资产小端双精度依次计算，只覆盖入选记录。",
            "- [账户表现](accounts.csv) 给出完整开发期、连续年度与独立年度的区间收益、最大回撤与年化夏普。年内回撤从年初重新计量，夏普以零无风险利率、日收益样本标准差和每年 252 日计算。",
            "- [配对归因](contrasts.csv) 收录 24 项对比、区间、集中度与剔除后结果。正向贡献占比按两大估值日的对数差合计除以所有正向日对数差之和计算。",
            "- [年度归因](yearly.csv) 收录两种起点下各项对比的年度累计对数差与相对增长。表中比例均以小数存储，名称带 bp 的列以基点计。",
        ]
    )
    return "\n\n".join(lines) + "\n"


def validate_outputs(summary, yearly, account, audit):
    check(audit.rows.sum() == N * 2 * len(CODES), "Coverage does not reconcile")
    check(
        audit.date_max.max() == "2023-12-29" and audit.date_min.min() == "2018-01-02",
        "Coverage out of range",
    )
    check(not summary.isna().any().any(), "Incomplete summary")
    check((summary.p_holm_24 >= summary.p_two_sided).all(), "Invalid adjustment")
    check((summary.ci_low_bp <= summary.ci_high_bp).all(), "Unexpected interval bounds")
    check(summary.p_holm_24.between(0, 1).all(), "Adjusted probability outside unit interval")
    check(
        len(account) == 169 and len(yearly) == 144 and len(summary) == 24,
        "Wrong output row count",
    )
    a = account.set_index(["code", "interval"])
    for f in FAMILIES:
        w = a.loc[(f.both, "development"), "growth"]
        r = a.loc[(BASE, "development"), "growth"]
        z = summary.loc[(summary.family == f.name) & (summary.term == "joint_vs_base")].iloc[0]
        np.testing.assert_allclose(z.relative, (1 + w) / (1 + r) - 1, atol=1e-12, rtol=0)
    for _, row in summary.iterrows():
        check(row.carry_wins + row.carry_losses + row.carry_ties == len(YEARS), "Carry counts")
        check(row.reset_wins + row.reset_losses + row.reset_ties == len(YEARS), "Reset counts")
    ab = yearly.set_index(["family", "term", "year"])
    for f in FAMILIES:
        for kind in ("carry", "reset"):
            for y in YEARS:
                growth = np.array([1 + a.loc[(c, f"{kind}_{y}"), "growth"] for c in f.codes])
                r, d, p, j = growth
                expected = np.array([j / r, d / r, p / r, j / d, j / p, j * r / (d * p)]) - 1
                observed = [ab.loc[(f.name, t, y), kind + "_relative"] for t in TERMS]
                np.testing.assert_allclose(observed, expected, atol=1e-12, rtol=0)


def run():
    os.umask(0o077)
    daily, resets, audit = load()
    account = account_table(daily, resets)
    summary, yearly = compute(daily, resets)
    validate_outputs(summary, yearly, account, audit)
    note = write_note(summary, yearly, account)
    for name, df in (
        ("input_audit", audit),
        ("accounts", account),
        ("contrasts", summary),
        ("yearly", yearly),
    ):
        df.to_csv(HERE / f"{name}.csv", index=False, float_format="%.15g")
    (HERE / "README.md").write_text(note, encoding="utf-8")
    print(
        f"Verified {len(audit)} account slices, {len(daily)} paired days, {len(summary)} contrasts."
    )


if __name__ == "__main__":
    run()
