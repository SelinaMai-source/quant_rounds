"""Render the registered comparison and check the aggregate evidence."""

from __future__ import annotations

import json

import pandas as pd
import pyarrow.parquet as pq

from .native import FEES, REF, require
from .run import LOCK, REGISTRY, verify_revision
from .screen import OUT, WORK, sha

LEAD = "fb_open_count__RESID_LINEAR"
NAMES = {"FIVE_ADD": "Five", "TEN_ADD": "Ten", "BOTH_ADD": "双头", "RESID_LINEAR": "残差"}


def short(code):
    if code == REF:
        return code
    factor, mode = code.split("__")
    return ("开板次数" if factor == "fb_open_count" else factor[4:12]) + " · " + NAMES[mode]


def tests(first, second, stress):
    return {
        "higher_sharpe_and_cagr": min(
            first.delta_sharpe, second.delta_sharpe, first.delta_cagr, second.delta_cagr
        )
        > 0,
        "holm_growth": max(first.p_holm, second.p_holm) < 0.05,
        "dsr": min(first.dsr, second.dsr) >= 0.95,
        "stress": stress.delta_sharpe.ge(0).all(),
        "annual_resets": first.reset_wins >= 5,
        "extension": second.delta_return > 0,
    }


def table(columns, rows):
    return "\n".join(
        "| " + " | ".join(row) + " |" for row in [columns, ["---"] * len(columns), *rows]
    )


def curve():
    """Plot cumulative relative wealth, separately reset for each stage."""
    import subprocess

    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import PercentFormatter

    font_file = subprocess.check_output(
        ["fc-match", "-f", "%{file}", "Noto Sans CJK SC"], text=True
    )
    font_manager.fontManager.addfont(font_file)
    family = font_manager.FontProperties(fname=font_file).get_name()
    mpl.rcParams.update(
        {
            "font.family": family,
            "axes.unicode_minus": False,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "svg.hashsalt": "round44",
            "font.size": 10,
            "axes.labelcolor": "#365568",
            "xtick.color": "#395466",
            "ytick.color": "#395466",
            "axes.edgecolor": "#c5d3db",
        }
    )
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    fig.subplots_adjust(top=0.73, bottom=0.16, left=0.075, right=0.97, wspace=0.25)
    fig.text(
        0.075,
        0.91,
        "开板次数残差修正  /  相对 R7 的累计净值优势",
        size=16,
        weight="normal",
        color="#122f42",
    )
    fig.text(
        0.075, 0.83, "每阶段独立起算，纵轴为方案净值除以同日基准净值后减一。", color="#45606f"
    )
    for a, stage, title in zip(
        ax, ["stage1", "stage2"], ["2018–2025", "2026 年 1 月至 7 月 24 日"], strict=True
    ):

        def series(mode, code, s=stage):
            path = WORK / "accounts" / mode / "daily" / s / "S0" / (code + ".parquet")
            return pd.read_parquet(path).set_index("trade_date").total_asset

        ref = series("S0", REF)
        a.set_title(title, loc="left", color="#21384a", size=11)
        a.grid(axis="y", color="#e4ecf0", lw=0.8)
        a.axhline(0, color="#506577", lw=1)
        for mode, label, c in [
            ("SHUFFLE", "日内打乱一次", "#c57735"),
            ("S0", "原始因子", "#067c7b"),
        ]:
            ratio = series(mode, LEAD) / ref - 1
            a.plot(ratio.index, ratio.values, color=c, label=label, lw=1.5)
        a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        a.margins(x=0.01)
        if stage == "stage2":
            a.set_xticks(pd.date_range("2026-01-01", "2026-07-01", freq="MS"))
            a.xaxis.set_major_formatter(mdates.DateFormatter("%m 月"))
        else:
            a.set_xticks(pd.date_range("2018-01-01", "2025-01-01", freq="YS"))
            a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.95),
        frameon=False,
        ncol=2,
    )
    fig.savefig(OUT / "relative_wealth.png", dpi=150)
    fig.savefig(WORK / "preview.png", dpi=85)
    plt.close(fig)


def render():
    lock = json.loads(LOCK.read_bytes())
    logic = verify_revision(lock)
    for k, expected in logic.items():
        require(sha(OUT.parents[1] / "core/round44" / k) == expected, "Different code revision")
    registered = pd.read_csv(REGISTRY)
    require(len(registered) == lock["inference"]["family_size"], "Wrong family size")
    codes = registered.loc[registered.primary_account, "trial"].tolist()
    data = pd.read_csv(OUT / "paired.csv").set_index(["code", "period"])
    metrics = pd.read_csv(OUT / "metrics.csv")
    shuffle = pd.read_csv(OUT / "placebo.csv").set_index(["code", "period"])
    flips = pd.read_csv(OUT / "boundary_attribution.csv").set_index(["code", "period"])
    factors = pd.read_csv(OUT / "screening_verified.csv").set_index("factor")
    require(
        set(data.index.get_level_values(0)) == set(codes) and len(data) == 4 * len(codes),
        "Incomplete main accounts",
    )
    audit = json.loads((OUT / "account_audit.json").read_bytes())
    receipts = {
        m: audit[m]["verified_cash_accounts"] for m in ["S0", "ALLNAN", "SHUFFLE", "FUTURE"]
    }
    require(
        receipts == {"S0": 144, "ALLNAN": 18, "SHUFFLE": 18, "FUTURE": 18},
        "Incomplete native audit",
    )
    result = {}
    summary = []
    inference = []
    sensitivity = []
    details = []
    for code in codes:
        s, t = data.loc[(code, "stage1")], data.loc[(code, "stage2")]
        pressure = metrics[
            metrics.code.eq(code)
            & metrics.period.isin(["stage1", "stage2"])
            & metrics.fee.ne("S0")
        ]
        require(len(pressure) == 6, "Incomplete stress test")
        name = short(code)
        ref = code == REF
        if not ref:
            passed = {k: bool(v) for k, v in tests(s, t, pressure).items()}
            result[code] = {"criteria": passed, "passed": all(passed.values())}
        verdict = "基准" if ref else ("通过" if result[code]["passed"] else "未通过")
        wins = "—" if ref else f"{int(s.reset_wins)}/{int(s.reset_losses)}/{int(s.reset_ties)}"
        hit = "—" if ref else f"{factors.at[code.split('__')[0], 'boundary_win']:.2%}"
        summary.append(
            [
                name,
                f"{s.sharpe:.4f}",
                f"{s.cagr:.2%}",
                f"{-s.max_dd:.2%}",
                wins,
                f"{t.sharpe:.4f}",
                f"{t.net_return:.2%}",
                f"{-t.max_dd:.2%}",
                hit,
                verdict,
            ]
        )
        for key, x in [("stage1", s), ("stage2", t)]:
            f = flips.loc[(code, key)]
            count = pq.ParquetFile(
                WORK
                / "accounts"
                / "S0"
                / key
                / "books"
                / FEES["S0"]
                / code
                / "terminal.parquet"
            ).metadata.num_rows
            period = "第一" if key == "stage1" else "第二"
            inference.append(
                [
                    name,
                    period,
                    f"{x.delta_sharpe:+.4f}",
                    f"[{x.delta_sharpe_low:+.4f}, {x.delta_sharpe_high:+.4f}]",
                    "—" if ref else f"{x.p_raw:.4f}",
                    "—" if ref else f"{x.p_holm:.4f}",
                    f"{x.dsr:.4f}",
                    str(int(x.trades)),
                    f"{x.win_rate:.2%}",
                    str(count),
                ]
            )
            fees = metrics[metrics.code.eq(code) & metrics.period.eq(key)].set_index("fee")
            sensitivity.append(
                [
                    name,
                    period,
                    *[f"{fees.at[k, 'sharpe']:.4f}" for k in FEES],
                    f"{shuffle.at[(code, key), 'sharpe']:.4f}",
                    str(int(f.first_changed)),
                    str(int(f.different_top2_set)),
                    str(int(f.risk_scale_changes)),
                    f"{f.new_accuracy:.2%}",
                    f"{int(f.improvements)}/{int(f.mistakes)}",
                ]
            )
        details.append(
            [
                name,
                *[
                    f"{data.at[(code, k), 'sharpe']:.4f} / {data.at[(code, k), 'cagr']:.2%} / {-data.at[(code, k), 'max_dd']:.2%}"
                    for k in ["dev", "holdout"]
                ],
            ]
        )
    require(
        not any(r["passed"] for r in result.values()),
        "Update interpretation for changed estimates",
    )
    decision = {
        "decision": "RETAIN_R7",
        "baseline": lock["reference"],
        "frozen_sha256": sha(LOCK),
        "registered": len(registered),
        "total_accounts": sum(receipts.values()),
        "native_accounts": receipts,
        "admitted": lock["admitted"],
        "experiments": result,
        "promoted": [],
        "PRODUCTION_CONFIG_CHANGED": False,
        "AUTO_PROMOTE": False,
    }
    (OUT / "decision.json").write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n")
    return [
        table(
            [
                "方案",
                "Sharpe Ⅰ",
                "CAGR Ⅰ",
                "最大回撤 Ⅰ",
                "重置胜/负/平",
                "Sharpe Ⅱ",
                "区间收益 Ⅱ",
                "最大回撤 Ⅱ",
                "开发 2/3",
                "裁决",
            ],
            summary,
        ),
        table(
            [
                "方案",
                "阶段",
                "ΔSharpe",
                "95% 区间",
                "增长 p",
                "Holm p",
                "DSR",
                "平仓",
                "胜率",
                "期末持仓",
            ],
            inference,
        ),
        table(
            [
                "方案",
                "阶段",
                "S0",
                "S1",
                "S2",
                "S3",
                "打乱 S0",
                "第一变动日",
                "前二集合变动日",
                "风控变化日",
                "旧 2/3 判对率",
                "改对/改错",
            ],
            sensitivity,
        ),
        table(
            [
                "方案",
                "2018–2023 Sharpe / CAGR / 最大回撤",
                "2024–2025 Sharpe / CAGR / 最大回撤",
            ],
            details,
        ),
    ]


if __name__ == "__main__":
    tables = render()
    screen = pd.read_csv(OUT / "screening_verified.csv")
    rows = []
    for row in screen.itertuples():
        rows.append(
            [
                row.factor if row.pool == "A" else row.factor[4:12],
                f"{row.coverage:.2%}",
                f"{row.max_abs_corr:.3f}",
                f"{row.five_residual_rank_ic:+.4f} ({row.five_residual_rank_ic_wins})",
                f"{row.ten_residual_rank_ic:+.4f} ({row.ten_residual_rank_ic_wins})",
                f"{row.head_win:.2%}",
                str(row.head_wins),
                f"{row.boundary_win:.2%}",
                row.gate,
            ]
        )
    tables.append(
        table(
            [
                "候选",
                "覆盖",
                "最大相关",
                "Five IC（正年）",
                "Ten IC（正年）",
                "前五胜率",
                "胜年",
                "2/3 胜率",
                "门槛",
            ],
            rows,
        )
    )
    curve()
    template = (OUT.parents[1] / "core/round44/research.md.in").read_text()
    for i, t in enumerate(tables):
        template = template.replace(f"{{TABLE{i}}}", t)
    (OUT / "ROUND44_RESEARCH_REPORT.md").write_text(template)
