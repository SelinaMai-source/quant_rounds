"""Render the registered tests and audited historical slices, with no new candidate search."""

from pathlib import Path

import pandas as pd

from core.round27.io import write_json, write_text
from core.round44.native import REF, read, require
from core.round45.report import evaluate, markdown

from . import protocol as p

NAMES = [REF, *p.NAMES]
PHASES = ["stage1", "stage2"]
CAPTIONS = {
    "stage1": "2018–25",
    "stage2": "2026 至 7/24",
    "dev": "2018–23",
    "holdout": "2024–25",
}


def data():
    return {
        name: pd.read_csv(p.OUT / (name + ".csv"))
        for name in ("paired", "metrics", "resets", "permutation", "counterfactual", "history")
    }


def summary(table, codes):
    rows = []
    for code in codes:
        a, b = [table.loc[(code, period)] for period in PHASES]
        tally = " / ".join(f"{a['reset_' + k]:.0f}" for k in ("wins", "losses", "ties"))
        rows.append(
            [
                code,
                f"{a.sharpe:.4f}",
                f"{a.cagr:.2%}",
                f"{-a.max_dd:.2%}",
                "基准" if code == REF else tally,
                f"{b.sharpe:.4f}",
                f"{b.net_return:+.2%}",
                f"{100 * b.delta_return:+.2f}",
            ]
        )
    return markdown(
        [
            "方案",
            "阶段一 Sharpe",
            "年化",
            "最大回撤",
            "胜 / 负 / 平",
            "阶段二 Sharpe",
            "阶段二收益",
            "相对 R7（百分点）",
        ],
        rows,
    )


def tables(inputs):
    names = NAMES
    paired = inputs["paired"]
    metrics = inputs["metrics"]
    main = paired[paired.code.isin(names)].set_index(["code", "period"])
    old = inputs["history"].set_index(["code", "period"])
    previous = [REF, "R45_HF_W05", "RESID_LINEAR", "scaled_hhi_pre_five", "add_turn_p5_five"]
    stress = metrics[metrics.code.isin(names)].pivot(
        index=["period", "code"], columns="fee", values="sharpe"
    )
    results = {"primary": summary(main, names), "historical": summary(old, previous)}
    rows = []
    checks = []
    for period in [*PHASES, "dev", "holdout"]:
        for code in names:
            r = main.loc[(code, period)]
            rows.append(
                [
                    CAPTIONS[period],
                    code,
                    f"{r.sharpe:.4f}",
                    f"{r.cagr:.2%}",
                    f"{-r.max_dd:.2%}",
                    f"{r.trades:.0f}",
                    f"{r.win_rate:.2%}",
                    "—"
                    if code == REF
                    else f"{r.delta_sharpe:+.4f} [{r.delta_sharpe_low:+.4f}, {r.delta_sharpe_high:+.4f}]",
                ]
            )
            if period in PHASES:
                checks.append(
                    [
                        CAPTIONS[period],
                        code,
                        *[
                            f"{stress.at[(period, code), fee]:.4f}"
                            for fee in ("S0", "S1", "S2", "S3")
                        ],
                        "—" if code == REF else f"{r.p_raw:.4f}",
                        "—" if code == REF else f"{r.p_holm:.4f}",
                        f"{r.dsr:.4f}",
                        f"{r.dsr_padded:.4f}",
                    ]
                )
    results["splits"] = markdown(
        ["时段", "方案", "Sharpe", "年化", "回撤", "平仓笔数", "胜率", "ΔSharpe [95% 区间]"],
        rows,
    )
    results["checks"] = markdown(
        ["时段", "方案", "S0", "S1", "S2", "S3", "原始 p", "Holm p", "DSR", "加历史 DSR"],
        checks,
    )
    resets = inputs["resets"].set_index(["code", "year"])
    results["years"] = markdown(
        ["年份", *names],
        [
            [
                year,
                *[
                    f"{resets.at[(c, year), 'net_return']:.2%} {resets.at[(c, year), 'outcome']}"
                    for c in names
                ],
            ]
            for year in range(2018, 2027)
        ],
    )
    results["random"] = markdown(
        [
            "时段",
            "方案",
            "倍率",
            "实测 Sharpe",
            "置换 Q1 / 中位 / Q3",
            "排名",
            "单侧 p",
            "调整 p",
        ],
        [
            [
                CAPTIONS[r.period],
                r.code,
                "原生" if r.risk == "native" else "固定",
                f"{r.sharpe:.4f}",
                f"{r.q25:.4f} / {r.median:.4f} / {r.q75:.4f}",
                f"{r.rank:.0f}/51",
                f"{r.p_perm:.4f}",
                f"{r.p_perm_holm:.4f}",
            ]
            for r in inputs["permutation"].itertuples()
            if r.period in PHASES
        ],
    )
    paths = pd.concat([pd.read_csv(p.OUT / (g + "_changes.csv")) for g in p.GROUPS])
    counter = inputs["counterfactual"].set_index(["code", "period"])
    rows = []
    for phase in PHASES:
        changes = (
            paths.loc[paths.year.eq(2026) if phase == "stage2" else paths.year.lt(2026)]
            .groupby("code")
            .sum()
        )
        for c in p.NAMES:
            v = counter.loc[(c, phase)]
            z = changes.loc[c]
            rows.append(
                [
                    CAPTIONS[phase],
                    c,
                    z.rank1,
                    z.rank2,
                    z.changed_days,
                    z.risk_changes,
                    f"{v.fixed_return:.2%}",
                    f"{v.native_return:.2%}",
                    f"{100 * v.native_minus_fixed:+.3f}",
                ]
            )
    results["counter"] = markdown(
        [
            "时段",
            "方案",
            "首位变化",
            "次位变化",
            "任一变化",
            "倍率变化",
            "锁定收益",
            "原生收益",
            "倍率贡献（百分点）",
        ],
        rows,
    )
    return results


def run():
    inputs = data()
    gates = {name: evaluate(name, inputs) for name in p.NAMES}
    eligible = [name for name, d in gates.items() if d["status"] == "ELIGIBLE_FOR_REVIEW"]
    require(not eligible, "Manual narrative must be reviewed if the decision changes")
    require(
        read(p.OUT / "verification.json")["registered_books"] == 904, "Incomplete verification"
    )
    result = {
        "reference": read(p.LOCK)["reference"],
        "decision": "RETAIN_R7_REF",
        "eligible": eligible,
        "primary": gates,
        "PRODUCTION_CONFIG_CHANGED": False,
        "AUTO_PROMOTE": False,
        "LLM_CALLS": 0,
        "manifest_sha256": p.sha(p.LOCK),
        "brief": {
            "title": "精简后的四个方案，暂不替换 R7",
            "rows": [
                [
                    "保留观察  /  两因子第三头 3%",
                    "阶段一 Sharpe 增加 0.062，但最大回撤扩大 2.83 个百分点。2026 年收益落后 7.90 个百分点，置换排名 42/51。",
                ],
                [
                    "同权重比较  /  七列缩至两列",
                    "5% 版本的 2026 年收益从 -0.67% 升至 +0.78%，仍落后 R7。同期四个新方案按原生倍率与固定倍率回放，收益均一致。",
                ],
                [
                    "暂缓  /  两条残差路线",
                    "双残差与 Ridge 在两个阶段都落后。HHI 在旧版只调整 Five，在本轮同时进入双头，旧版的稳定性未能直接转移。",
                ],
            ],
        },
    }
    write_json(p.OUT / "decision.json", result)
    text = Path(__file__).with_name("report.md.in").read_text()
    for key, value in tables(inputs).items():
        text = text.replace("{{" + key + "}}", value)
    require("{{" not in text, "Unresolved table")
    write_text(p.OUT / "ROUND46_RESEARCH_REPORT.md", text)
    first, card = text.split("## 1.")[0], text.split("## 6.")[-1]
    write_text(
        p.OUT / "FINAL_DECISION.md", first + "## 候选方案" + card.split("候选方案", 1)[-1]
    )


if __name__ == "__main__":
    run()
