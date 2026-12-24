"""Generate and validate the two-account comparison from its frozen summaries."""

from pathlib import Path
from datetime import datetime
from io import BytesIO
from zipfile import ZipFile
from statistics import median
import csv, json, math
import openpyxl, xlsxwriter

ROOT = Path(__file__).resolve().parent
HISTORY = ROOT.parent / "r47_dev_attribution_20261224"
DEST = ROOT / "F11_2024-2026.xlsx"


def rows(name, folder=ROOT):
    with (folder / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def obj(name):
    return json.loads((ROOT / name).read_text())


def near(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=2e-11), (a, b)


def date(s):
    return datetime.fromisoformat(s)


def convert(r):
    v = {
        k: float(r[k])
        for k in [
            "n",
            "start_nav",
            "nav",
            "net_return",
            "cagr",
            "sharpe",
            "max_dd",
            "trades",
            "wins",
            "win_rate",
        ]
    }
    assert 0 <= v["max_dd"] <= 1
    near(v["wins"] / v["trades"], v["win_rate"])
    near(v["nav"] / v["start_nav"] - 1, v["net_return"])
    v["max_dd"] *= -1
    return v


codes = ["R7_REF", "F11_rawF_open"]
names = ["R7", "F11"]
fees = {"S0": "标准费用", "S1": "买入加 10 基点", "S2": "买入加 20 基点", "S3": "历史印花税"}
periods = ["2024-2026", "2024-2025", "2024-2024", "2025-2025", "2026-2026"]
labels = ["全区间", "2024–2025", "2024", "2025", "2026 年内"]
data = {(r["fee"], r["period"], r["code"]): convert(r) for r in rows("metrics.csv")}
reset = {(int(r["year"]), r["code"]): convert(r) for r in rows("archived_cash_resets.csv")}
p = obj("paired.json")
v = obj("verification.json")
curves = [
    (date(r["date"]), float(r["R7"]), float(r["F11"]), float(r["relative"]))
    for r in rows("private/curve.csv")
]
switch = {(r["group"], int(r["rank"])): r for r in rows("switches.csv")}
matched = rows("private/matched_trades.csv")
pairs = {}
for rank in [1, 2]:
    z = [r for r in matched if r["group"] == "substitution" and int(r["rank"]) == rank]
    assert all(r["entry_date_R7"] == r["entry_date_F11"] for r in z)
    ds = [float(r["profit_F11"]) - float(r["profit_R7"]) for r in z]
    a = switch["substitution", rank]
    near(sum(ds) / len(ds), float(a["F11"]) - float(a["R7"]))
    assert len(ds) == int(a["events"])
    pairs[rank] = (sum(x > 0 for x in ds), median(ds))
dev = {r["code"]: r for r in rows("accounts.csv", HISTORY) if r["interval"] == "development"}
contrast = [r for r in rows("contrasts.csv", HISTORY) if r["family"] == "A"]
assert p["best_year"] == 2024 and p["top_days"] == ["2024-02-08", "2026-01-14"]
assert sum(v["changed_top2"].values()) == 59 and sum(v["changed_risk"].values()) == 1
assert len(data) == 40 and len(reset) == 6 and len(curves) == p["n"] == 619
assert curves[0][0] == date("2024-01-02") and curves[-1][0] == date("2026-07-24")
assert all(t[0] < u[0] for t, u in zip(curves, curves[1:]))
assert all(
    v[k]
    for k in (
        "match_original_five",
        "match_original_ten",
        "match_rebuilt_five",
        "match_archived_plans",
    )
)
for _, a, b, r in curves:
    near(b / a - 1, r)
near(curves[-1][-1], p["relative_growth"])


def pair(f="S0", t=0):
    return [data[f, periods[t], c] for c in codes]


r7, f11 = pair()
for j, r in enumerate(pair(), 1):
    near(curves[-1][j], r["nav"])
    h = 300000
    dd = 0
    for u in curves:
        h = max(h, u[j])
        dd = min(dd, u[j] / h - 1)
    near(dd, r["max_dd"])
    near(sum(int(t["events"]) for t in switch.values() if t[names[j - 1]]), r["trades"])
near(f11["sharpe"] - r7["sharpe"], p["sharpe_delta"])
stream = BytesIO()
book = xlsxwriter.Workbook(stream, {"in_memory": True, "strings_to_urls": False})
book.set_properties(
    {
        "title": "开板次数替换五日涨幅  |  F11 与 R7",
        "author": "量化研究",
        "comments": "历史模拟，止于 2026 年 7 月 24 日。",
    }
)
navy = "#132F46"
teal = "#007D75"
slate = "#4B697D"
gold = "#965400"
pale = "#EBF6F3"
blue = "#EDF3FA"


def fmt(**kw):
    return book.add_format(
        dict(
            {
                "font_name": "Microsoft YaHei",
                "font_size": 10,
                "font_color": navy,
                "valign": "vcenter",
            },
            **kw,
        )
    )


title = fmt(bg_color=navy, font_color="white", font_size=17, bold=True, indent=1)
sub = fmt(bg_color=blue, font_color=slate, indent=1)
band = fmt(bg_color=teal, font_color="white", font_size=11, bold=True, indent=1)
head = fmt(bg_color="#DDE8EE", align="center", font_size=10, bold=True, text_wrap=True)
note = fmt(bg_color="#F2F6F8", font_color="#345364", indent=1, text_wrap=True)
warning = fmt(bg_color="#FFF0D9", font_color=gold, indent=1, text_wrap=True)
N = "#,##0"
money = "#,##0.00"
pct = "0.00%;-0.00%;0.00%"
growth = "+0.00%;-0.00%;0.00%"
sr = "0.000;-0.000;0.000"
diff = "+0.000;-0.000;0.000"
pp = "+0.00;-0.00;0.00"
dt = "yyyy-mm-dd"
styles = {}


def cellstyle(k, shade=0):
    if (k, shade) not in styles:
        opts = {"bg_color": ["#FFFFFF", "#F5F8FB", pale, "#FBF1DC"][shade], "align": "center"}
        if k is not None:
            opts["num_format"] = k
        if shade == 2:
            opts.update(bold=True, font_color=teal)
        styles[k, shade] = fmt(**opts)
    return styles[k, shade]


def sheet(name, widths, heading, caption, freeze=2, zoom=90):
    s = book.add_worksheet(name)
    s.widths = widths
    s.hide_gridlines(2)
    s.set_zoom(zoom)
    s.freeze_panes(freeze, 1)
    s.set_default_row(22)
    s.set_landscape()
    s.set_paper(9)
    s.center_horizontally()
    s.set_margins(0.22, 0.22, 0.36, 0.42)
    s.fit_to_pages(1, 1)
    s.set_tab_color(teal if name in ["研究概览", "交易归因", "区间检验"] else slate)
    s.set_footer("&L历史模拟   /   截至 2026-07-24&R&P   /   &N", {"margin": 0.2})
    for j, w in enumerate(widths):
        s.set_column(j, j, w)
    strip(s, 1, heading, title, 38)
    strip(s, 2, caption, sub, 26)
    return s


def strip(s, i, txt, sty=band, h=24):
    s.merge_range(i - 1, 0, i - 1, len(s.widths) - 1, txt, sty)
    s.set_row(i - 1, h)


def hdr(s, i, items):
    s.set_row(i - 1, 29)
    assert len(items) == len(s.widths)
    for j, x in enumerate(items):
        s.write(i - 1, j, x, head)


def line(s, i, items, kinds, shade=None):
    assert len(items) == len(kinds) == len(s.widths)
    if shade is None:
        shade = i % 2
    for j, (a, k) in enumerate(zip(items, kinds)):
        s.write(i - 1, j, "—" if a is None else a, cellstyle(k, shade))


def table(s, i, tag, label, r, shade=None):
    line(
        s,
        i,
        [
            tag,
            label,
            r["n"],
            r["start_nav"],
            r["nav"],
            r["net_return"],
            r["cagr"],
            r["sharpe"],
            r["max_dd"],
            r["trades"],
            r["win_rate"],
        ],
        [None, None, N, money, money, pct, pct, sr, pct, N, pct],
        shade,
    )


W = [18, 11, 10, 17, 17, 12, 12, 11, 13, 10, 12]
cols = [
    "区间",
    "组合",
    "交易日",
    "期初资产（元）",
    "期末资产（元）",
    "区间收益",
    "年化收益",
    "夏普",
    "最大回撤",
    "平仓笔数",
    "胜率",
]
s = sheet(
    "研究概览",
    W,
    "开板次数替换五日涨幅   |   F11 与 R7 的连续账户比较",
    "2024 年 1 月 2 日至 2026 年 7 月 24 日     /     619 个交易日     /     标准费用     /     每组初始资金 30 万元",
)
strip(
    s,
    3,
    "F11 期末资产比 R7 高 8.02%，夏普差为 +0.073。95% 区间跨零，现有证据不足以确认稳定优势。",
    band,
    29,
)
hdr(s, 4, cols)
for i, (label, r) in enumerate(zip(names, pair())):
    table(s, 5 + i, "全区间", label, r, i * 2)
strip(
    s,
    7,
    "Five 占 10%，F11 用分钟开板次数替换五日涨幅。Ten 占 90%，两组共用原预测。下图均以同一连续账户为准。",
    note,
    25,
)
daily = "每日净值"


def chart(row, series, title_text, axis, high):
    c = book.add_chart({"type": "line"})
    for label, col, color in series:
        c.add_series(
            {
                "name": label,
                "categories": [daily, 5, 0, len(curves) + 4, 0],
                "values": [daily, 5, col, len(curves) + 4, col],
                "line": {"color": color, "width": 1.7},
            }
        )
    c.set_title(
        {
            "name": title_text,
            "name_font": {"name": "Microsoft YaHei", "size": 12, "color": navy},
        }
    )
    c.set_x_axis(
        {
            "date_axis": True,
            "num_format": "yyyy-mm",
            "major_unit": 4,
            "major_unit_type": "months",
            "label_position": "low",
            "num_font": {"color": slate, "size": 9},
            "line": {"color": "#BDCCD7"},
        }
    )
    c.set_y_axis(
        {
            "num_format": axis,
            "num_font": {"color": slate, "size": 9},
            "major_gridlines": {"visible": True, "line": {"color": "#E3EBF0"}},
        }
    )
    c.set_chartarea({"border": {"color": "#DFE9ED"}})
    c.set_legend(
        {"position": "bottom", "font": {"size": 10}} if len(series) > 1 else {"none": True}
    )
    c.show_hidden_data()
    c.set_size({"width": sum(round(w * 7 + 5) for w in W) - 10, "height": high})
    s.insert_chart(row - 1, 0, c, {"x_offset": 3, "y_offset": 4})


chart(8, [("R7", 3, "#405F90"), ("F11", 4, teal)], "累计净值   /   期初为 1", "0.0", 249)
chart(17, [("相对增长", 5, "#AD6517")], "相对增长   /   F11 净值除以 R7 净值再减一", "0%", 184)
strip(
    s,
    24,
    "两组累计收益相差 43.28 个百分点，期末资产相差 129,853.25 元。相对增长以 R7 期末资产为分母，两者含义不同。",
    note,
    25,
)
strip(
    s,
    25,
    "该区间已参与过候选筛选，本次为历史复算。两组均使用次日开盘信息选股，再按同一开盘价加滑点模拟成交，实际能否成交仍待验证。",
    warning,
    34,
)
s.print_area("A1:K25")
s = sheet(
    "逐年对照",
    W,
    "逐年比较   |   跨年持仓与独立起算",
    "2026 年仅计至 7 月 24 日。两个口径都按标准费用计算。年化收益是按日历天数折算的比率，短期结果不代表全年。",
)
strip(s, 3, "01     连续账户分段    ·    每年沿用上一年末的持仓和资金")
hdr(s, 4, cols)
for j, t in enumerate([2, 3, 4, 1]):
    for l, (name, r) in enumerate(zip(names, pair("S0", t))):
        table(s, 5 + 2 * j + l, labels[t], name, r, l * 2)
strip(s, 13, "02     逐年独立起算    ·    年初各以 30 万元现金重新开始，沿用历史独立账户记录")
hdr(s, 14, cols)
for j, y in enumerate([2024, 2025, 2026]):
    for l, (name, c) in enumerate(zip(names, codes)):
        table(s, 15 + 2 * j + l, labels[j + 2], name, reset[y, c], l * 2)
strip(
    s,
    21,
    "两种口径下，F11 的收益在 2024 年和 2026 年内较高，2025 年较低。2026 年内收益差从连续口径的 +4.84 个百分点缩至独立口径的 +1.31 个百分点。",
    note,
    34,
)
strip(
    s,
    22,
    "各段最大回撤以期初和段内历次高点为参照，负值越接近零代表回撤越浅。平仓笔数和胜率均按实际卖出日归属。",
    sub,
    28,
)
s.print_area("A1:K22")
s = sheet(
    "费用压力",
    [13, 16, 11, 9, 16, 16, 12, 12, 10, 12, 10, 11],
    "费用压力   |   四种计费方式下的绝对与相对表现",
    "S0 采用标准费用，S1、S2 在标准买入滑点上分别增加 10、20 个基点。S3 沿用历史印花税率，本区间与标准费用相同。",
    4,
    85,
)
strip(
    s,
    3,
    "全区间 F11 在四种费用口径下的年化收益和夏普均较高。四组使用相同市场数据，不能视作四次独立验证。",
    band,
    26,
)
hdr(s, 4, ["费用"] + cols)
i = 5
for j, f in enumerate(fees):
    for t in range(5):
        for name, r in zip(names, pair(f, t)):
            line(
                s,
                i,
                [
                    f,
                    labels[t],
                    name,
                    r["n"],
                    r["start_nav"],
                    r["nav"],
                    r["net_return"],
                    r["cagr"],
                    r["sharpe"],
                    r["max_dd"],
                    r["trades"],
                    r["win_rate"],
                ],
                [None, None, None, N, money, money, pct, pct, sr, pct, N, pct],
                2 if t == 0 else j % 2,
            )
            s.set_row(i - 1, 19)
            i += 1
s.autofilter(3, 0, 43, 11)
s.repeat_rows(0, 3)
s.fit_to_pages(1, 2)
s.set_h_pagebreaks([24])
s.print_area("A1:L44")
s = sheet(
    "交易归因",
    [24, 13, 13, 17, 17, 18, 16, 19],
    "交易归因   |   第二名换股改善了平均单笔收益",
    "按信号日及名次对齐已平仓交易。下表仅反映单笔费后回报的等权均值，未按仓位或持有时长加权。",
)
strip(s, 3, "01     标准费用下的交易配对    ·    相同日期、相同名次，换股组的实际买入日也相同")
hdr(
    s,
    4,
    [
        "交易类别",
        "名次",
        "事件数",
        "R7 均值",
        "F11 均值",
        "均差（百分点）",
        "F11 较优次数",
        "中位差（百分点）",
    ],
)
i = 5
for group, label in [
    ("substitution", "双方买入不同股票"),
    ("same", "双方买入相同股票"),
    ("R7_only", "仅 R7 有已平仓交易"),
    ("F11_only", "仅 F11 有已平仓交易"),
]:
    for rank in [1, 2]:
        z = switch[group, rank]
        a, b = [float(z[k]) if z[k] else None for k in names]
        d = (b - a) * 100 if a is not None and b is not None else None
        if d is not None and abs(d) < 1e-10:
            d = 0
        win, med = pairs[rank] if group == "substitution" else (None, None)
        line(
            s,
            i,
            [label, rank, int(z["events"]), a, b, d, win, None if med is None else med * 100],
            [None, N, N, pct, pct, pp, N, pp],
            2 if i == 6 else i % 2,
        )
        i += 1
strip(
    s,
    13,
    "第二名有 41 对换股，其中 F11 有 19 对收益较高。均差为 +1.81 个百分点，中位差为 −0.49 个百分点，较大的个别收益对均值影响明显。",
    note,
    35,
)
strip(
    s,
    14,
    "第一名有 15 对换股，其中 F11 有 10 对收益较高，但均差为 −0.19 个百分点。单边记录不代表另一组必然没有下单。",
    note,
    30,
)
strip(s, 15, "02     选股与仓位差异    ·    名单或顺序改变的天数与成交笔数含义不同")
hdr(
    s,
    16,
    [
        "年份",
        "训练样本",
        "预测样本",
        "训练标签截止",
        "前两名变动日",
        "仓位系数变动日",
        "R7 平仓笔数",
        "F11 平仓笔数",
    ],
)
for j, z in enumerate(v["folds"]):
    y = str(z["year"])
    a, b = pair("S0", j + 2)
    line(
        s,
        17 + j,
        [
            labels[j + 2],
            z["train"],
            z["test"],
            date(z["maturity"]),
            v["changed_top2"][y],
            v["changed_risk"][y],
            a["trades"],
            b["trades"],
        ],
        [None, N, N, dt, N, N, N, N],
    )
strip(
    s,
    20,
    "前两名在 59 个信号日发生变化，仓位系数仅有 1 天不同。平仓交易还受可用资金、停牌及此前持仓影响，不能将全部净值差归因于换股。",
    warning,
    35,
)
strip(
    s,
    21,
    "Five 每年使用此前三年的已成熟标签重训。原 Five、Ten 预测、F11 重建预测与历史交易计划均已核对一致。2026 年截至 7 月 24 日。",
    note,
    33,
)
s.print_area("A1:H21")
s = sheet(
    "区间检验",
    [25, 17, 17, 17, 17, 17, 17],
    "区间检验   |   优势有多依赖少数时间段",
    "差值均按 F11 减 R7 计算。相对增长使用两组增长倍数之比减一。2026 年截至 7 月 24 日。",
)
strip(s, 3, "01     连续账户夏普差    ·    同日配对，按 20 个交易日分块重抽 5,000 次")
hdr(s, 4, ["区间", "交易日", "夏普差", "95% 下限", "95% 上限", "单侧 p 值", "相对增长"])
line(
    s,
    5,
    [
        "2024 至 2026 年内",
        p["n"],
        p["sharpe_delta"],
        *p["ci"],
        p["right_tail_p"],
        p["relative_growth"],
    ],
    [None, N, diff, diff, diff, "0.0000", growth],
    2,
)
strip(
    s,
    6,
    "95% 区间跨过零，且单侧检验没有通过 5% 门槛。这里检验单个历史对比，未消除此前从众多候选中选优造成的偏差。",
    warning,
    30,
)
strip(s, 7, "02     相对增长敏感性    ·    仅剔除指定日期的日收益，保留其他日期的原有持仓路径")
hdr(
    s,
    8,
    [
        "完整区间",
        "剔除 2024 年",
        "剔除两日",
        "同时剔除",
        "正相对收益月",
        "观察月数",
        "正月占比",
    ],
)
line(
    s,
    9,
    [
        p["relative_growth"],
        p["without_year"],
        p["without_days"],
        p["without_both"],
        p["positive_months"],
        p["months"],
        p["positive_months"] / p["months"],
    ],
    [growth, growth, growth, growth, N, N, pct],
    2,
)
strip(
    s,
    10,
    "贡献最大的年份为 2024 年，贡献最大的两天为 2024-02-08 和 2026-01-14。同时剔除时重叠日期只扣一次，结果转为 −1.66%。",
    note,
    32,
)
strip(s, 11, "03     早期对照    ·    2018–2023 年共 1,457 个交易日，检验删减和补入的不同作用")
hdr(
    s,
    12,
    [
        "相对 R7 的方案",
        "累计收益",
        "最大回撤",
        "夏普",
        "相对增长",
        "日均差（基点）",
        "校正后 p 值",
    ],
)
for i, (label, code, term) in enumerate(
    [
        ("R7 原组合", "R7_REF", None),
        ("仅删五日涨幅", "F11_drop", "delete_vs_base"),
        ("仅加开板次数", "full_rawF_open", "add_vs_base"),
        ("F11 同时替换", "F11_rawF_open", "joint_vs_base"),
    ]
):
    z = dev[code]
    other = (
        [None] * 3
        if not term
        else [
            float(next(q for q in contrast if q["term"] == term)[k])
            for k in ("relative", "daily_log_bp", "p_holm_24")
        ]
    )
    line(
        s,
        13 + i,
        [label, float(z["growth"]), float(z["max_drawdown"]), float(z["sharpe"]), *other],
        [None, pct, pct, sr, growth, diff, "0.0000"],
        2 if i == 3 else i % 2,
    )
strip(
    s,
    17,
    "早期日均差为两组日对数收益差的均值，采用双侧检验并对 24 个对比作 Holm 校正，与上方夏普差的单侧检验口径不同。",
    note,
    30,
)
strip(s, 18, "04     可执行性与解释边界")
strip(
    s,
    19,
    "开板次数统计分钟收盘由封板转为未封板的次数，存在同分钟内开板又回封而未计入的可能。完整数据要到信号日收盘时才可得。",
    note,
    32,
)
strip(
    s,
    20,
    "两组均使用次日开盘价判断入选与仓位，并以该开盘价为成交参考。模拟还使用全天成交量判断零成交、以日内高低价限制滑点，具备前视风险。",
    warning,
    35,
)
strip(
    s,
    21,
    "此前筛选已观察过本区间。共同成交假设不能保证偏差相互抵消，现有比较只适合评价历史模拟表现。",
    warning,
    29,
)
s.print_area("A1:G21")
s = sheet(
    daily,
    [19, 19, 19, 15, 15, 18, 17, 17],
    "每日净值   |   619 个交易日的账户对照",
    "2024-01-02 至 2026-07-24   /   标准费用   /   期初资产各为 300,000 元   /   连续账户跨年保留仓位",
    5,
    90,
)
strip(
    s,
    3,
    "净值按资产除以期初 30 万元计算。相对增长为当日 F11 资产除以 R7 资产再减一，日收益以上一估值日资产为分母。",
    note,
    30,
)
strip(
    s, 4, "图表数据   ·   首日无持仓，日收益记零。筛选日期仅用于查阅，概览图仍显示全部交易日。"
)
hdr(
    s,
    5,
    [
        "日期",
        "R7 资产（元）",
        "F11 资产（元）",
        "R7 净值",
        "F11 净值",
        "相对增长",
        "R7 日收益",
        "F11 日收益",
    ],
)
before = prev = 300000
for i, (d, a, b, q) in enumerate(curves):
    line(
        s,
        i + 6,
        [d, a, b, a / 300000, b / 300000, q, a / before - 1, b / prev - 1],
        [dt, money, money, "0.0000", "0.0000", growth, growth, growth],
    )
    before, prev = a, b
s.autofilter(4, 0, len(curves) + 4, 7)
s.conditional_format(
    5,
    5,
    len(curves) + 4,
    5,
    {
        "type": "3_color_scale",
        "min_color": "#F7D2CB",
        "mid_type": "num",
        "mid_value": 0,
        "mid_color": "#FFFFFF",
        "max_color": "#BCE3D5",
    },
)
s.repeat_rows(0, 4)
s.fit_to_pages(1, 0)
s.print_area(0, 0, len(curves) + 4, 7)
book.close()
payload = stream.getvalue()
with ZipFile(BytesIO(payload)) as archive:
    assert archive.testzip() is None
    assert not any("externalLinks" in x for x in archive.namelist())
    for name in archive.namelist():
        if name.endswith(".xml") or name.endswith(".rels"):
            txt = archive.read(name)
            assert b"/home/" not in txt and b'TargetMode="External"' not in txt
wb = openpyxl.load_workbook(BytesIO(payload))
assert len(wb.worksheets) == 6 and len(wb.worksheets[0]._charts) == 2
for chart in wb.worksheets[0]._charts:
    for ser in chart.series:
        assert ser.val.numRef.numCache.ptCount == len(curves)
        assert ser.cat.numRef.numCache.ptCount == len(curves)
for ws in wb:
    assert ws.freeze_panes
    for row in ws:
        assert all(c.data_type not in ("f", "e") for c in row)
near(wb.worksheets[0]["I6"].value, f11["max_dd"])
near(wb["每日净值"]["F624"].value, p["relative_growth"])
assert wb["每日净值"].max_row == 624 and wb["费用压力"].max_row == 44
DEST.write_bytes(payload)
assert DEST.read_bytes() == payload
print(DEST.name, len(payload), "bytes", [(x.title, x.max_row, len(x._charts)) for x in wb])
