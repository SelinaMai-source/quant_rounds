"""Predeclared point estimates, paired circular blocks and Holm adjustment."""

import json

import numpy as np
import pandas as pd

from .inputs import MAN, OUT, PRIVATE, digest, dump, verify
from .signals import CODES


def holm(p):
    values = np.asarray(p, dtype=float)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Invalid marginal probability")
    indices = np.argsort(values)
    q = np.zeros_like(values)
    q[indices] = np.minimum(
        1, np.maximum.accumulate(values[indices] * np.arange(len(values), 0, -1))
    )
    return q


def sharpe(a):
    return np.sqrt(252) * a.mean(axis=-1) / a.std(axis=-1, ddof=1)


def inference(daily, draws=5000, block=20):
    """One index tape across all portfolios. Resample synchronous returns in blocks."""
    a = daily[["V5", *CODES]].to_numpy().T
    if a.shape[1] < block * 3 or not np.isfinite(a).all():
        raise ValueError("Bad return calendar")
    observed = sharpe(a)
    delta = observed[1:] - observed[0]
    rng = np.random.default_rng(25117)
    n = a.shape[1]
    result = []
    for offset in range(0, draws, 100):
        starts = rng.integers(0, n, (min(draws - offset, 100), (n + block - 1) // block, 1))
        take = ((starts + np.arange(block)) % n).reshape(len(starts), -1)[:, :n]
        batch = sharpe(a[:, take])
        result.append(batch[1:] - batch[0])
    samples = np.concatenate(result, axis=1)
    if not np.isfinite(samples).all():
        raise ValueError("Insufficient bootstrap variance")
    p = (1 + ((samples - delta[:, None]) >= delta[:, None]).sum(axis=1)) / (draws + 1)
    lo, hi = np.quantile(samples, [0.025, 0.975], axis=1)
    adjusted = holm(p)
    return pd.DataFrame(
        {
            "code": CODES,
            "block": block,
            "draws": draws,
            "seed": 25117,
            "sharpe_delta": delta,
            "low": lo,
            "high": hi,
            "one_sided": p,
            "holm": adjusted,
            "status": np.where((adjusted <= 0.05) & (delta > 0), "PASS", "FAIL"),
        }
    )


def details():
    evidence = pd.read_csv(OUT / "evidence.csv").set_index("code", verify_integrity=True)
    curves = {}
    rows = []
    for code in ["V5", *CODES]:
        item = evidence.loc[code]
        path = PRIVATE / (code + "-nav.parquet")
        if (
            item.nav_sha256 != digest(path)
            or item.score_sha256 != digest(PRIVATE / (code + "-scores.parquet"))
            or item.manifest_sha256 != digest(MAN)
            or item.scenario != "S0"
            or item.fees != "ROUND7_FLAT_5BP"
        ):
            raise ValueError("Account receipt mismatch")
        nav = pd.read_parquet(path).set_index("trade_date", verify_integrity=True).total_asset
        if (
            not nav.index.is_monotonic_increasing
            or nav.index.min().year != 2018
            or nav.index.max().year != 2023
            or nav.iloc[0] != 300000
            or not np.isfinite(nav).all()
            or not nav.gt(0).all()
        ):
            raise ValueError("Unexpected portfolio")
        if curves and not nav.index.equals(curves["V5"].index):
            raise ValueError("Paired dates differ")
        curves[code] = nav
        days = (nav.index[-1] - nav.index[0]).days
        rows.append(
            {
                "code": code,
                "sharpe": sharpe(nav.pct_change().iloc[1:].to_numpy()),
                "cagr": (nav.iloc[-1] / nav.iloc[0]) ** (365.25 / days) - 1,
                "max_drawdown": (nav / nav.cummax() - 1).min(),
                "completed": item.completed,
            }
        )
    returns = pd.DataFrame(curves).pct_change().iloc[1:]
    boot = inference(returns)
    annual = (1 + returns).groupby(returns.index.year).prod() - 1
    annual.index.name = "year"
    for code in CODES:
        annual["delta_" + code] = annual[code] - annual.V5
    return pd.DataFrame(rows), boot, annual


def report(meta, metrics, boot, annual):
    inputs = pd.read_csv(OUT / "data_audit.csv")
    adj = json.loads((OUT / "orthogonality.json").read_text())
    parity = json.loads((OUT / "parity.json").read_text())
    ranks = pd.read_csv(OUT / "attribution.csv").set_index("code")
    count = int(boot.status.eq("PASS").sum())
    lines = [
        "# 换手峰值能否带来额外排序信息",
        "",
        f"**仅作探索。** 三个固定方案中，{count} 个达到本次校正后的正向差异门槛。本试验只使用 2018–2023 年，保留原研究裁决和生产配置。",
        "",
        "## 原生账户结果",
        "",
        "| 方案 | Sharpe | CAGR | 最大回撤 | 完成交易 | ΔSharpe 与 95% 区间 | 单侧 p | Holm p | 研究判定 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in metrics.itertuples():
        s = f"| {row.code} | {row.sharpe:.3f} | {row.cagr:.2%} | {row.max_drawdown:.2%} | {row.completed} |"
        if row.code == "V5":
            lines.append(s + " — | — | — | 对照 |")
        else:
            b = boot.set_index("code").loc[row.code]
            lines.append(
                s
                + f" {b.sharpe_delta:+.3f} [{b.low:.3f}, {b.high:.3f}] | {b.one_sided:.4f} | {b.holm:.4f} | {b.status} |"
            )
    lines.extend(
        [
            "",
            (
                f"TSC20 有 {int(annual.delta_TSC20.gt(0).sum())} 年收益超过基准，"
                f"但 2021 年落后 {100 * (-annual.loc[2021, 'delta_TSC20']):.2f} 个百分点。"
                f"剔除集中度后的 RESID20 仅有 {int(annual.delta_RESID20.gt(0).sum())} 年领先。"
                "三个区间都覆盖零。当前结果不足以支持增加任一信号，也无法证明真实增量严格为零。"
            ),
            "",
            "## 近邻检验与执行归因",
            "",
            (
                "HHI20 为近 20 个有效交易日换手占比平方和的负值。TSC20 为峰值与均值之比的负值。"
                "RESID20 取 TSC20 分位对 HHI20 分位及常数回归的残差。基准分位权重 90%，新增信号分位权重 10%。"
                "按融合顺序重排原分数，冻结名次预算和信号缺失标的原位。"
            ),
            "",
            (
                f"两个原始信号有 {adj['matched_days']} 个可计算日期，日均截面 Spearman 为 {adj['raw_neighbor_mean_daily_spearman']:.4f}。"
                f"回归后，残差与近邻分位的逐日 Pearson 绝对值最大为 {adj['projection_max_abs_pearson']:.2e}。"
                f"残差再取秩后，与近邻的日均 Spearman 为 {adj['residual_reranked_mean_spearman']:.4f}。"
                "回归消除了投影样本内的线性秩成分，再次排序不能保证正交。"
            ),
            "",
            "| 方案 | 有效观测 | 与基准日均秩相关 | 第一名变化日 | 第二名变化日 | 第二名有实际额度时变化日 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for code, row in ranks.iterrows():
        lines.append(
            f"| {code} | {row.valid_names} | {row.mean_daily_spearman_vs_base:.4f} | {row.changed_first} | {row.changed_second} | {row.changed_positive_second} |"
        )
    lines.extend(
        [
            "",
            (
                f"开发期有 {meta['candidate_days']:,} 个候选日和 {meta['signals']:,} 条预测。首次校验发现预算为零的整日不进入委托文件，"
                f"经核对，剩余 {meta['enabled_days']} 个出单日的 {meta['enabled_signals']:,} 条记录与预测键及分数完全一致。"
                "全部候选参与信号计算，名次变化只统计出单日。仓位乘数大于百万分之一视为有实际额度。名次变化不保证成交。"
            ),
            "",
            "## 自然年收益",
            "",
            "| 年份 | V5 | HHI20 | TSC20 | RESID20 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for year, row in annual.iterrows():
        lines.append(
            f"| {year} | " + " | ".join(f"{row[k]:.2%}" for k in ["V5", *CODES]) + " |"
        )
    lines.extend(
        [
            "",
            "## 数据与边界",
            "",
            (
                "本试验受《涨跌停位置与换手突增》对功能近邻的讨论启发，研究范围是冻结候选池的每日排序。"
                "原文的全市场组合、样本期和持有期均未复现。仅考察既有研究后提出的三个假设，开发期已经多次观察，无法提供独立验证。"
            ),
            "",
            (
                f"经 ZyQuant 从历史快照读取日换手、成交量、停牌状态及交易日历。含 2017 年预热的 {meta['trading_days']:,} 个日期与独立交易日历逐日一致。"
                f"直接使用供应商日换手小数。按年检查换手与成交量除以流通股本的比值，中位数介于 {inputs.rate_vs_volume_over_circulating.min():.4f} 和 {inputs.rate_vs_volume_over_circulating.max():.4f}。"
                "只核对数量级，不能据此认定该列等同于原文自由流通换手。"
            ),
            "",
            (
                f"只纳入信号日或更早标为可得的观测。{inputs.active.sum():,} 个非停牌且有成交的标的日中，"
                f"{inputs.invalid_or_unavailable.sum():,} 条不可用，窗口内不填补。另有 {inputs.vendor_updated_later.sum():,} 条源记录更新时间晚于交易日。"
                "供应商可得日与库内更新时间的含义不同，当前快照无法排除历史修订。详见 [输入审计](data_audit.csv)。"
            ),
            "",
            (
                f"账户按冻结的 S0 执行器、费用和名次预算重放，净值从 {parity['first']} 到 {parity['last']}。"
                f"限于区间右端，末两天内基准净值与历史切片有 {parity['different_boundary_days']} 日出现差异，期末差额 {parity['final_difference']:.2f} 元，此前均一致。"
                "执行器要求信号后至少有两个交易日，所以短账户不安排 12 月 28 日信号的次日新开仓。没有追加未来交易日。原账户的开盘信息与成交时点重合，现场可执行性仍须验证。"
            ),
            "",
            (
                "三项单侧检验使用同一个 20 日循环块索引，成对抽样 5,000 次。区间为逐方案百分位区间。"
                "用居中后的 ΔSharpe 重抽样构造单侧 p 值并对三项作 Holm 校正。点估计为正且校正值不高于 0.05 才标记 PASS。"
                "校正仅涵盖本次预注册的三项，不覆盖此前的研究。任何结果都不触发升级。"
            ),
            "",
            "[冻结规则](frozen_manifest.json) · [假设登记](multiple_testing_registry.csv) · [配对与校正](bootstrap.csv) · [年度增量](annual.csv) · [复现说明](../../core/round25_turnover/README.md)",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    meta = verify()
    metrics, boot, annual = details()
    metrics.to_csv(OUT / "summary.csv", index=False)
    boot.to_csv(OUT / "bootstrap.csv", index=False)
    annual.to_csv(OUT / "annual.csv")
    registry = pd.read_csv(OUT / "multiple_testing_registry.csv").set_index(
        "code", verify_integrity=True
    )
    if registry.trials.sum() != 3:
        raise ValueError("Unexpected trial count")
    registry.loc["V5", "status"] = "PASS"
    registry.loc[list(CODES), "status"] = boot.set_index("code").status
    registry.to_csv(OUT / "multiple_testing_registry.csv")
    (OUT / "REPORT.md").write_text(report(meta, metrics, boot, annual))
    dump(
        OUT / "decision.json",
        {
            "study": "development only",
            "trials": 3,
            "eligible_for_review": False,
            "AUTO_PROMOTE": False,
            "PRODUCTION_CONFIG_CHANGED": False,
            "CHANGE_MAIN_DECISION": False,
            "sha256": {
                p.name: digest(p)
                for p in sorted(OUT.iterdir())
                if p.is_file() and p.name != "decision.json"
            },
        },
    )
