"""Offline two-page Chinese decision brief with editable, searchable text."""

import json
from pathlib import Path

import pandas as pd
import pymupdf as pdf

from . import protocol as p

NAVY = "#102E46"
TEAL = "#027B70"
INK = "#122B40"
LIGHT = "#EAF5F2"
MUTED = "#50677A"
LINE = "#D6E2EA"
RED = "#AF4933"
GREY = "#F3F6F9"
WHITE = "#FFFFFF"
HIST = {
    p.REF: "R7  原始基准",
    "R45_HF_W05": "七因子第三头  5%",
    "RESID_LINEAR": "开板次数残差",
    "scaled_hhi_pre_five": "换手集中度  HHI",
    "add_turn_p5_five": "5 日均换手",
}
CURRENT = {
    p.REF: HIST[p.REF],
    **dict(
        zip(
            p.NAMES,
            ["两因子第三头  3%", "两因子第三头  5%", "开板次数 + HHI", "三因子 Ridge"],
            strict=True,
        )
    ),
}
FONTS = {k: pdf.Font(k) for k in ("helv", "hebo", "china-s")}


def rgb(hexcolor):
    return tuple(int(hexcolor[i : i + 2], 16) / 255 for i in (1, 3, 5))


class Sheet:
    def __init__(self, doc, index, title, subtitle):
        self.page = doc.new_page(width=1000, height=695)
        self.page.insert_font(fontname="Han", fontbuffer=FONTS["china-s"].buffer)
        self.rect(0, 0, 1000, 7, TEAL)
        self.text(
            42, 40, "EQUITY RESEARCH     /     R7     +     ROUND 46", 11, TEAL, bold=True
        )
        self.text(958, 40, f"2026.12.20       /       0{index}   OF   02", 11, MUTED, end=True)
        self.text(42, 87, title, 31, NAVY)
        self.text(42, 117, subtitle, 14, MUTED)
        self.rect(42, 654, 916, 1, LINE)
        self.text(
            42,
            678,
            "内部研究  ·  30 万元分阶段独立起步  ·  费用沿用原版 5 bp  ·  历史区间已观察，未进行生产切换",
            11,
            MUTED,
        )
        self.text(958, 678, "RESEARCH ONLY", 10, MUTED, end=True, bold=True)

    def rect(self, x, y, w, h, color):
        self.page.draw_rect(pdf.Rect(x, y, x + w, y + h), color=None, fill=rgb(color))

    def text(self, x, y, value, size=13, color=INK, end=False, bold=False, limit=916):
        face = ("hebo" if bold else "helv") if value.isascii() else "china-s"
        width = FONTS[face].text_length(value, fontsize=size)
        if width > limit + 1:
            size *= limit / width
            width = limit
        if size < 9:
            raise ValueError("Text too long for decision card")
        self.page.insert_text(
            (x - width if end else x, y),
            value,
            fontname="Han" if face == "china-s" else face,
            fontsize=size,
            color=rgb(color),
        )

    def table(self, names, table):
        headers = [
            ("方案", 55),
            ("Sharpe", 270),
            ("年化收益", 366),
            ("最大回撤", 467),
            ("胜 / 负 / 平", 570),
            ("Sharpe", 676),
            ("收益", 785),
            ("相对 R7", 945),
        ]
        self.rect(42, 138, 916, 29, NAVY)
        self.text(55, 158, "原生账户", 12, WHITE)
        self.text(221, 158, "阶段一    2018 - 2025", 12, WHITE)
        self.text(601, 158, "阶段二    2026 年初至 7 月 24 日", 12, WHITE)
        self.rect(42, 167, 916, 30, GREY)
        for i, (label, x) in enumerate(headers):
            self.text(x, 187, label, 11, MUTED, end=i != 0, bold=True)
        for i, (code, label) in enumerate(names.items()):
            a = table.loc[(code, "stage1")]
            b = table.loc[(code, "stage2")]
            y = 197 + 38 * i
            self.rect(42, y, 916, 38, LIGHT if i == 0 else WHITE if i % 2 == 1 else "#F6F9FB")
            self.text(55, y + 24, label, 14, NAVY, limit=158)
            tally = "/".join(
                str(int(a[k])) for k in ["reset_wins", "reset_losses", "reset_ties"]
            )
            values = [
                f"{a.sharpe:.3f}",
                f"{a.cagr:.2%}",
                f"{-a.max_dd:.2%}",
                "--" if not i else tally,
                f"{b.sharpe:.3f}",
                f"{b.net_return:+.2%}",
                "--" if not i else f"{100 * b.delta_return:+.2f} pp",
            ]
            for j, value in enumerate(values, 1):
                color = INK if j != 7 or i == 0 else TEAL if b.delta_return > 0 else RED
                self.text(
                    headers[j][1], y + 24, value, 14, color, end=True, bold=j in (1, 6, 7)
                )
        self.rect(588, 167, 1, 220, LINE)
        self.text(
            42,
            407,
            "胜负平按完整年度逐年现金重置后与 R7 对比。末列为阶段二累计收益差，单位为百分点。",
            11,
            MUTED,
        )

    def note(self, k, headline, detail, shade=TEAL):
        y = 428 + 60 * k
        self.rect(42, y, 3, 44, shade)
        self.text(56, y + 14, headline, 15, NAVY, limit=890)
        self.text(56, y + 38, detail, 12.5, MUTED, limit=890)


def run(out: Path = p.OUT):
    doc = pdf.open()
    prior = pd.read_csv(out / "history.csv").set_index(["code", "period"])
    one = Sheet(
        doc,
        1,
        "原有候选各自改善了什么？",
        "同一基准、同一截至日。对比长期收益、回撤和近期表现，供团队选择下一步验证方向。",
    )
    one.table(HIST, prior)
    one.note(
        0,
        "长期复合增长  /  七因子第三头",
        "年化比基准高 3.39 个百分点，八年中五年胜出。最大回撤扩大 2.24 个百分点，2026 年转为亏损。",
    )
    one.note(
        1,
        "近期收益  /  开板次数残差",
        "2026 年领先 17.43 个百分点，排在 50 个置换样本之前。但开发期只排第 28，完整年度仅 3 胜 5 负。",
        RED,
    )
    one.note(
        2,
        "小幅调整  /  换手集中度",
        "HHI 在阶段一只改变 22 天的前两名排序。独立重置 5 胜 1 负 2 平，2026 年约多赚 309 元。均换手另列，近期落后。",
    )
    one.text(
        42,
        631,
        "资料取自历史账户。两项换手方案按 7 月 24 日截取原始净值，未套用 11 月底结果。",
        11,
        MUTED,
    )
    second = pd.read_csv(out / "paired.csv").set_index(["code", "period"])
    meta = json.loads((out / "decision.json").read_text())
    brief = meta["brief"]
    two = Sheet(
        doc,
        2,
        brief["title"],
        "仅测试登记的四个方案。冻结原双头和交易规则，各做 50 次日内置换，并单独锁定原始倍率复核。",
    )
    two.table(CURRENT, second)
    for i, (headline, detail) in enumerate(brief["rows"]):
        two.note(i, headline, detail, RED if i == 2 else TEAL)
    two.text(
        42,
        631,
        "数据限制  /  HHI 的 59,291 个有效窗口中有 28,865 个含后续更新的估值记录，历史原始版本未获确认。",
        11,
        MUTED,
    )
    doc.set_metadata({"title": "R7 基准与纯因子候选对比", "subject": "Round 46"})
    doc.subset_fonts()
    doc.save(out / "CANDIDATE_BRIEF.pdf", deflate=True, garbage=4, no_new_id=True)
    doc.close()


if __name__ == "__main__":
    run()
