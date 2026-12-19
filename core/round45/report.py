"""Publish aggregate tables and evaluate the two predeclared candidates."""

import pandas as pd

from core.round27.io import write_json, write_text
from core.round44.native import REF, read, require

from . import attribution, concentration, statistics, verify
from . import protocol as p

ROOT = p.OUT
PHASES = ["stage1", "stage2"]
PRIMARY = [REF, p.RES, *p.WEIGHTS]


def markdown(header, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join([line(header), line(["---"] * len(header)), *map(line, rows)])


def evaluate(name, tables):
    paired = tables["paired"].set_index(["code", "period"])
    stress = tables["metrics"].set_index(["code", "period", "fee"])
    perms = tables["permutation"].set_index(["code", "period", "risk"])
    tests = {
        "five_reset_wins": paired.loc[(name, "stage1"), "reset_wins"] >= 5,
        "positive_extension": paired.loc[(name, "stage2"), "delta_return"] > 0,
    }
    for phase in PHASES:
        row = paired.loc[(name, phase)]
        tests.update(
            {
                phase + "_sharpe": row.delta_sharpe > 0,
                phase + "_cagr": row.delta_cagr > 0,
                phase + "_holm": row.p_holm < 0.05,
                phase + "_dsr": row.dsr >= 0.95,
                phase + "_stress": all(
                    stress.loc[(name, phase, fee), "delta_sharpe"] >= 0
                    for fee in ["S1", "S2", "S3"]
                ),
            }
        )
        for risk in ["native", "fixed"]:
            rec = perms.loc[(name, phase, risk)]
            tests[phase + "_" + risk + "_above_null_median"] = rec.sharpe > rec["median"]
    return {
        "status": "ELIGIBLE_FOR_REVIEW" if all(tests.values()) else "REJECT",
        "gates": {k: bool(v) for k, v in tests.items()},
    }


def repeat_check():
    prior = p.WORK / "first_pass"
    hashes = []
    for group in ("residual", "hf"):
        file = group + "_receipts.csv"
        fields = ["stage", "fee", "code", "signal_sha256", "risk_sha256", "daily_sha256"]
        fresh = pd.read_csv(ROOT / file)[fields]
        pd.testing.assert_frame_equal(
            fresh, pd.read_csv(prior / file)[fields], check_exact=True
        )
        hashes.append(fresh)
    for file in [
        "paired.csv",
        "metrics.csv",
        "permutation.csv",
        "residual_changes.csv",
        "hf_changes.csv",
    ]:
        require(p.sha(ROOT / file) == p.sha(prior / file), "Reproduction drift")
    require(sum(map(len, hashes)) == len(list(p.tasks())), "Missing replication")
    write_json(
        ROOT / "repeat_check.json",
        {
            "accounts": sum(map(len, hashes)),
            "signal_risk_and_daily_sha256_equal": True,
            "first_workers": [24, 10],
            "repeat_workers": [23, 11],
            "change": "Reformatted the account adapter and rebuilt without a ledger cache.",
            "first_domain": read(prior / "verification.json")["execution_domain"],
            "repeat_domain": read(ROOT / "verification.json")["execution_domain"],
            "economic_receipts": p.sha(ROOT / "paired.csv"),
            "manifest": p.sha(p.LOCK),
        },
    )


def performance(tables, phase, detailed=False):
    source = tables["paired"]
    x = source[source.period.eq(phase)].set_index("code")
    m = tables["metrics"]
    stress = m[m.period.eq(phase)].pivot(index="code", columns="fee", values="sharpe")
    rows = []
    for name in PRIMARY:
        groups = [(name, [name])]
        if name != REF:
            if detailed:
                groups += [(c, [c]) for c in p.nulls(name)]
            else:
                groups.append((f"{name} 置换中位数", p.nulls(name)))
        for label, keys in groups:
            v = x.loc[keys].median(numeric_only=True)
            cost = stress.loc[keys].median()
            wlt = " / ".join(f"{v['reset_' + k]:g}" for k in ("wins", "losses", "ties"))
            rows.append(
                [
                    label,
                    f"{v.sharpe:.4f}",
                    f"{v.cagr:.2%}",
                    f"{-v.max_dd:.2%}",
                    f"{v.net_return:.2%}",
                    wlt,
                    *(f"{cost[k]:.4f}" for k in ["S1", "S2", "S3"]),
                    "—" if name == REF else f"{v.p_holm:.4f}",
                    f"{v.dsr:.4f}",
                ]
            )
    return markdown(
        [
            "方案",
            "S0 Sharpe",
            "CAGR",
            "MaxDD",
            "收益",
            "胜 / 负 / 平",
            "S1",
            "S2",
            "S3",
            "Holm p",
            "DSR",
        ],
        rows,
    )


def key_tables(t):
    m = t["paired"]
    sub = m.loc[m.code.isin(PRIMARY)]
    splits = markdown(
        ["阶段", "方案", "Sharpe", "CAGR", "最大回撤", "成交", "胜率", "ΔSharpe [95% 区间]"],
        [
            [
                r.period,
                r.code,
                f"{r.sharpe:.4f}",
                f"{r.cagr:.2%}",
                f"{-r.max_dd:.2%}",
                r.trades,
                f"{r.win_rate:.2%}",
                "—"
                if r.code == REF
                else f"{r.delta_sharpe:+.4f} [{r.delta_sharpe_low:+.4f}, {r.delta_sharpe_high:+.4f}]",
            ]
            for r in sub.itertuples()
        ],
    )
    perm = markdown(
        [
            "阶段",
            "原始方案",
            "倍率",
            "实测",
            "置换 Q1 / 中位 / Q3",
            "IQR",
            "排名",
            "百分位",
            "单侧 p",
        ],
        [
            [
                r.period,
                r.code,
                r.risk,
                f"{r.sharpe:.4f}",
                f"{r.q25:.4f} / {r.median:.4f} / {r.q75:.4f}",
                f"{r.iqr:.4f}",
                f"{int(r.rank)}/{r.n_null + 1}",
                f"{r.percentile:g}%",
                f"{r.p_perm:.4f}",
            ]
            for r in t["permutation"].itertuples()
            if r.period in PHASES or r.code == p.RES
        ],
    )
    reset = t["resets"].set_index(["code", "year"])
    years = markdown(
        ["年份", *PRIMARY],
        [
            [
                y,
                *[
                    f"{reset.at[(c, y), 'net_return']:.2%} {reset.at[(c, y), 'outcome']}"
                    for c in PRIMARY
                ],
            ]
            for y in range(2018, 2027)
        ],
    )
    return splits, perm, years


def publish(t, detail):
    decisions = {c: evaluate(c, t) for c in p.WEIGHTS}
    require(
        all(d["status"] == "REJECT" for d in decisions.values()),
        "Review changed empirical findings",
    )
    require(
        read(ROOT / "verification.json")["registered_verified_books"] == len(list(p.tasks())),
        "Missing receipts",
    )
    write_json(
        ROOT / "decision.json",
        {
            "reference": read(p.LOCK)["reference"],
            "decision": "RETAIN_R7_REF",
            "PRODUCTION_CONFIG_CHANGED": False,
            "AUTO_PROMOTE": False,
            "LLM_CALLS": 0,
            "design_sha256": p.sha(p.LOCK),
            "primary": decisions,
            "replication": {
                "code": p.RES,
                "eligible": False,
                "reason": "Previously selected diagnostic. Extension is a reused partial sample.",
            },
            "permutation": t["permutation"]
            .query("period in ['stage1','stage2']")
            .to_dict("records"),
        },
    )
    paths = markdown(
        [
            "时段",
            "R7",
            "仅头内解并列",
            "固定倍率",
            "原生倍率",
            "头内并列贡献",
            "其余换序贡献",
            "倍率贡献",
            "合计",
            "仅融合并列贡献¹",
        ],
        [
            [
                r.period if r.code == p.RES else "stage2 · 44191",
                *[
                    f"{v:.2%}"
                    for v in (r.ref_return, r.tie_return, r.fixed_return, r.native_return)
                ],
                *[
                    f"{100 * v:+.4f}"
                    for v in (r.ties, r.selection, r.risk, r.total, r.fused_only)
                ],
            ]
            for r in detail.itertuples()
            if r.code in [p.RES, p.nulls(p.RES)[0]]
            and (r.code == p.RES or r.period == "stage2")
        ],
    )
    splits, perms, years = key_tables(t)
    content = (p.REPO / "core/round45/research.md.in").read_text()
    for key, value in {
        "phase1": performance(t, "stage1"),
        "phase2": performance(t, "stage2"),
        "splits": splits,
        "perms": perms,
        "years": years,
        "paths": paths,
    }.items():
        content = content.replace("{{" + key + "}}", value)
    write_text(ROOT / "ROUND45_RESEARCH_REPORT.md", content)
    write_text(
        ROOT / "ALL_CONTROLS.md",
        "# 逐种子独立账户\n\nN01 至 N50 对应登记表的种子。压力列为 Sharpe。阶段二只有一个不完整年度。\n\n## 2018–2025\n\n"
        + performance(t, "stage1", True)
        + "\n\n## 2026 至 7 月 24 日\n\n"
        + performance(t, "stage2", True)
        + "\n",
    )
    write_text(
        ROOT / "FINAL_DECISION.md",
        content.split("## 1.")[0]
        + "\n[完整报告](ROUND45_RESEARCH_REPORT.md) · [逐种子账户](ALL_CONTROLS.md) · [逐项门槛](decision.json)\n",
    )


if __name__ == "__main__":
    verify.run()
    detail, _ = attribution.run()
    concentration.run()
    tables = statistics.run()
    if (p.WORK / "first_pass").is_dir():
        repeat_check()
    publish(tables, detail)
