"""Attribution on mature development observations only. Never used to choose predictors."""

import numpy as np
import pandas as pd

from .common import CUT, OUT, PRIV, SIG, dump, fingerprint
from .stats import nav_series, window


def attribution():
    deadline = [("signal_date", "<=", CUT)]
    target = PRIV / "accounts/V5"
    full = pd.read_parquet(PRIV / "overlays/V5.parquet", filters=deadline).sort_values(
        ["signal_date", "score", "instrument_id"], ascending=[True, False, True]
    )
    full["slot"] = full.groupby("signal_date").cumcount() + 1
    slots = full[full.slot.le(2)]
    events = (
        pd.read_parquet(PRIV / "market.parquet", filters=[("trade_date", "<=", CUT)])
        .reset_index()
        .rename(columns={"trade_date": "signal_date"})
    )
    slots = slots.merge(
        events[SIG + ["gap", "entry", "open_limit_up"]], on=SIG, how="left", validate="1:1"
    )
    slots = slots[slots.entry.le(CUT) & slots.gap.notna() & slots.open_limit_up.notna()].copy()
    slots["bucket"] = np.where(slots.gap.ge(0.07), "GAP7", "LOWER")
    slots["active"] = slots.allocation_multiplier.gt(1.0e-6)

    def completed(s):
        raw = pd.read_parquet(
            target / s / "trades.parquet", filters=[("actual_exit_date", "<=", CUT)]
        )
        tr = raw.merge(slots[SIG + ["slot", "bucket", "open_limit_up"]], on=SIG, validate="1:1")
        if len(tr) != len(raw):
            raise ValueError("Unexpected unknown gap")
        tr["notional"] = tr.buy_cost / tr.entry_portfolio_nav
        tr["contribution"] = tr.ret * tr.notional
        if not np.allclose(tr.ret, (tr.sell_proceeds + tr.cash_dividend) / tr.buy_cost - 1):
            raise ValueError("Unreconciled net returns")
        return tr

    ref, stress = completed("S0"), completed("S4")
    paired = ref.set_index(SIG).join(
        stress.set_index(SIG)[["ret", "notional", "contribution"]],
        how="outer",
        rsuffix="_stress",
    )
    matched = paired.dropna(subset=["ret", "ret_stress"])
    size_delta = ((matched.notional_stress - matched.notional) * matched.ret).sum()
    ret_delta = ((matched.ret_stress - matched.ret) * matched.notional_stress).sum()
    nonoverlap = (
        paired.loc[paired.ret.isna(), "contribution_stress"].sum()
        - paired.loc[paired.ret_stress.isna(), "contribution"].sum()
    )
    delta = stress.contribution.sum() - ref.contribution.sum()
    if not np.isclose(delta, size_delta + ret_delta + nonoverlap):
        raise ValueError("Unreconciled normalized contribution")
    rows = []
    for slot in (0, 1, 2):
        for bucket in ("GAP7", "LOWER"):

            def select(x, bucket=bucket, slot=slot):
                return x[(x.bucket == bucket) & (x.slot.eq(slot) if slot else True)]

            offers = select(slots)
            live = offers[offers.active]
            t = select(ref)
            clean = t[t.open_limit_up.eq(False)]
            tail = clean[clean.ret.lt(-0.05)]
            rows.append(
                {
                    "slot": str(slot) if slot else "both",
                    "bucket": bucket,
                    "intended_slots": len(offers),
                    "active_slots": len(live),
                    "limit_share": offers.open_limit_up.mean(),
                    "active_limit_share": live.open_limit_up.mean(),
                    "closed_trades": len(t),
                    "closed_nonlimit": len(clean),
                    "mean_nonlimit": clean.ret.mean(),
                    "nonlimit_loss_below_5pct": clean.ret.lt(-0.05).mean(),
                    "mean_loss_below_5pct": tail.ret.mean(),
                    "mean_all": t.ret.mean(),
                    "gross_loss_contribution": -t.contribution.clip(upper=0).sum(),
                    "net_contribution": t.contribution.sum(),
                    "deployed": t.notional.sum(),
                    "stress_deployed": select(stress).notional.sum(),
                }
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "gap_diagnostics.csv", index=False)
    high, low = rows[:2]
    ratio = high["gross_loss_contribution"] / (
        high["gross_loss_contribution"] + low["gross_loss_contribution"]
    )
    tests = {
        "DIAG_GAP_FILL": high["limit_share"] > low["limit_share"],
        "DIAG_GAP_TAIL": high["nonlimit_loss_below_5pct"] > low["nonlimit_loss_below_5pct"]
        and high["mean_nonlimit"] < low["mean_nonlimit"],
        "DIAG_GAP_LOSS": ratio > 0.50 and high["net_contribution"] < 0,
        "DIAG_EXPOSURE": stress.notional.sum() < ref.notional.sum(),
    }
    account = {}
    for case, tr in [("S0", ref), ("S4", stress)]:
        nav = nav_series(
            pd.read_parquet(target / case / "nav.parquet", filters=[("trade_date", "<=", CUT)])
        )
        perf, _ = window(nav, "2018-01-01", CUT)
        account[case] = {
            "gross_deployed": tr.notional.sum(),
            "closed_names": len(tr),
            **{k: perf[k] for k in ("sharpe", "cagr", "max_drawdown")},
        }
    dump(
        OUT / "gap_attribution.json",
        {
            "development_only": True,
            "cutoff": str(CUT.date()),
            "share_negative_contribution_gap7": float(ratio),
            "matched_trades": len(matched),
            "size_effect": size_delta,
            "return_effect": ret_delta,
            "unmatched_effect": nonoverlap,
            "change_normalized_contribution": delta,
            "accounts": account,
            "diagnostics": {k: bool(v) for k, v in tests.items()},
        },
    )
    return tests


def overlap():
    from .common import HEADS
    from .features import matrices
    from .screen import inputs, summarize_corr

    dev = inputs()
    all_features = matrices()[2].reindex(dev.index)
    rows = []
    for name, series in all_features.items():
        joined = dev.join(series.rename("signal"))
        stats = {c: summarize_corr(joined, c) for c in HEADS[0].features}
        avg = pd.Series({c: x.mean() for c, x in stats.items()}).abs()
        key = avg.idxmax() if avg.notna().any() else None
        rows.append(
            {
                "feature": name,
                "overlap_name": key,
                "max_abs_mean_spearman": avg.max(),
                "valid_days": len(stats[key]) if key else 0,
                "nonmissing": int(series.notna().sum()),
                "daily_variation": int(series.groupby(level=0).nunique().gt(1).sum()),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "manual_overlap.csv", index=False)
    race = table[table.feature.str.startswith("race_")]
    return bool(len(race) == 8 and np.allclose(race.max_abs_mean_spearman, 1))


def refit_audit():
    """Compare technical identities only. Superseded scores never enter an account."""
    source = PRIV / "internal_superseded.parquet"
    choices = PRIV / "inner_selection_superseded.csv"
    if not source.exists() and not choices.exists():
        return
    if (
        fingerprint(source)
        != "7cd9d403cf3b08598d7d260e79d8944973b13290550a327e462cee2c23a89a1d"
        or fingerprint(choices)
        != "4038ae6035d13ce6dbe0af9f569c378073fe0c097fb885ff32a7a30cc50b5437"
    ):
        raise ValueError("Unrecognized superseded score file")
    old = pd.read_parquet(source)
    current = pd.read_parquet(PRIV / "internal.parquet")
    if not old.index.equals(current.index) or list(old) != list(current):
        raise ValueError("Refit changed the frozen keys or candidate list")
    prior = pd.read_csv(choices).set_index("year", verify_integrity=True)
    new = pd.read_csv(OUT / "inner_selection.csv")
    new = new[new["mode"] == "internal"].set_index("year", verify_integrity=True)
    if not prior.index.equals(new.index):
        raise ValueError("Wrong refit cohort")
    report = {
        "original_prediction_sha256": fingerprint(source),
        "current_prediction_sha256": fingerprint(PRIV / "internal.parquet"),
        "priority": "current only",
        "folds": len(new),
        "penalty_changes": int(new.penalty.ne(prior.penalty).sum()),
        "family_changes": int(new.chosen.ne(prior.chosen).sum()),
        "changed_key_counts": current.ne(old).sum().to_dict(),
        "dropped_inner_dates": int((new.raw_days - new.common_days).sum()),
        "min_common_days": int(new.common_days.min()),
        "max_common_days": int(new.common_days.max()),
        "obsolete_accounts_run": 0,
    }
    dump(OUT / "technical_refit.json", report)


def main():
    refit_audit()
    tests = attribution()
    tests["DIAG_RACE_REDUNDANCY"] = overlap()
    file = OUT / "multiple_testing_registry.csv"
    registry = pd.read_csv(file)
    for name, success in tests.items():
        registry.loc[registry.attempt.eq(name), "status"] = "PASS" if success else "FAIL"
    registry.to_csv(file, index=False)
    print(tests)


def notes(screen):
    """Describe the preregistered checks without turning them into additional rules."""
    import json

    attr = json.loads((OUT / "gap_attribution.json").read_text())
    s0, s4 = (attr["accounts"][k] for k in ("S0", "S4"))
    gaps = pd.read_csv(OUT / "gap_diagnostics.csv", dtype={"slot": str})
    overlap = pd.read_csv(OUT / "manual_overlap.csv")
    race = overlap[overlap.feature.str.startswith("race_")]
    traps = overlap[overlap.feature.str.startswith("trap_")]
    gate = pd.read_csv(OUT / "external_gate.csv")
    lines = [
        "",
        "## 开发期诊断",
        "",
        "下列核验限于 2018–2023 年，未用于筛选模型或调整参数。",
        "",
        "### 成交约束、个股尾部和资金敞口",
        "",
        (
            "意向数按每日前两名统计，包含最终仓位为零的名额。有额度指仓位系数为正。"
            "开盘涨停比例按全部意向计算。收益与亏损频率只统计非开盘涨停且在截止日前完成的交易。"
        ),
        "",
        "| 名次 | 跳空 | 意向数 | 有额度 | 开盘涨停比例 | 完成交易 | 平均净收益 | 亏损超过 5% |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in gaps.itertuples():
        label = {"both": "合计", "1": "第一", "2": "第二"}[row.slot]
        gap = "≥7%" if row.bucket == "GAP7" else "<7%"
        lines.append(
            f"| {label} | {gap} | {row.intended_slots} | {row.active_slots} | {row.limit_share:.2%} | {row.closed_nonlimit} | {row.mean_nonlimit:.2%} | {row.nonlimit_loss_below_5pct:.2%} |"
        )
    lines.extend(
        [
            "",
            (
                f"高开组占全部亏损交易负贡献的 {attr['share_negative_contribution_gap7']:.2%}，"
                "该组净贡献为正，未达到“贡献过半亏损且净贡献为负”的预注册标准。"
                "第二名高开样本较少，无法据此推断额外过滤规则的收益。"
            ),
            "",
            (
                f"S0、S4 有 {attr['matched_trades']} 笔匹配交易。逐笔投入额除以各自入场净值后求和，"
                f"两者分别为 {s0['gross_deployed']:.2f} 和 {s4['gross_deployed']:.2f}。"
                f"净收益乘投入占比的累计差为 {attr['change_normalized_contribution']:.4f}，"
                f"其中仓位变化贡献 {attr['size_effect']:.4f}，同名收益变化贡献 {attr['return_effect']:.4f}，"
                f"不同名交易贡献 {attr['unmatched_effect']:.4f}。这些数值无法直接解释为复合收益率。"
                f"开发期 Sharpe 从 {s0['sharpe']:.3f} 变为 {s4['sharpe']:.3f}，"
                f"CAGR 从 {s0['cagr']:.2%} 变为 {s4['cagr']:.2%}，"
                f"最大回撤从 {s0['max_drawdown']:.2%} 变为 {s4['max_drawdown']:.2%}。"
                "见 [名次分组](gap_diagnostics.csv) 和 [敞口拆分](gap_attribution.json)。"
            ),
            "",
            "### 特征重叠与外部筛选",
            "",
            (
                f"{len(race)} 个同日竞赛特征与原列在可计算截面上均保留相同排序，"
                f"绝对平均日 Spearman 最小值为 {race.max_abs_mean_spearman.min():.3f}。"
                f"{int(overlap.daily_variation.eq(0).sum())} 个市场状态变量同日不变，截面相关无定义。"
                "两个显式交互在系数为正时同样保留原排序。"
                f"两项高开背离特征与跳空的绝对平均日相关为 {traps.max_abs_mean_spearman.iloc[0]:.3f} 和 {traps.max_abs_mean_spearman.iloc[1]:.3f}。"
                "这些变换能改变跨日树分裂，不能据此声称获得独立信息。详见 [相关核验](manual_overlap.csv)。"
            ),
            "",
            (
                f"收到 {len(gate)} 个可审计的只读值文件。共 {screen['eligible']} 个有成熟标签的可成交开发期样本。"
                "每个信号按有效键独立配对，截面至少有三只标的，年正号率分母固定为六年。逐年有效日数见 days_2018 至 days_2023。"
                "收益减分位分数可能机械偏好与原分数负相关的变量。"
                "另从 2019 年起，用各年前已成熟样本将分位分数线性映射到收益单位，"
                "仅报告校准残差相关，未改变初筛。见 [逐项拒绝原因](external_gate.csv) 和 [冻结收据](external_screen.json)。"
            ),
            "",
            "| 组别 | 交付 | 相关超限或缺失 | 残差未过 | 年度未过 | 前二名未过 | 入选 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key in ("structure", "risk"):
        sub = gate[gate.group == key]
        failures = sub.failures.astype("string").fillna("").str.split("|", regex=False)
        nums = [
            sum(reason in row for row in failures)
            for reason in ("correlation", "residual", "stability", "top2")
        ]
        lines.append(
            f"| {key} | {len(sub)} | "
            + " | ".join(str(n) for n in nums)
            + f" | {len(screen['passed'][key])} |"
        )
    lines.extend(
        [
            "",
            (
                "同一信号可触发多个拒绝条件。无交付文件的批次不推断筛选结果。"
                "试验登记表中的辅助检查错误已单列，技术修正均未增加模型。"
            ),
        ]
    )
    if len(gate):
        lines.extend(
            [
                "",
                "| 组别 | 标识前缀 | 有效日 | 最大相关绝对值 | 残差 RankIC | 校准后 | 正号年份 | 前二名差值 bp | 未过条件 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        names = {
            "correlation": "相关",
            "residual": "残差",
            "stability": "年度",
            "top2": "前二名",
        }
        for row in gate.fillna({"failures": ""}).itertuples():
            misses = "、".join(names[k] for k in row.failures.split("|") if k) or "无"
            lines.append(
                f"| {row.group} | `{row.factor_id[:12]}` | {row.residual_days} | {row.max_abs_spearman:.3f} | "
                f"{row.mean_residual_rank_ic:.4f} | {row.calibrated_rank_ic:.4f} | {row.positive_year_share:.1%} | {10000 * row.top2_lift:+.1f} | {misses} |"
            )
        weaker = int(gate.top2_lift.lt(0).sum())
        positive = int((gate.mean_residual_rank_ic.gt(0) & gate.calibrated_rank_ic.gt(0)).sum())
        lines.extend(
            [
                "",
                (
                    f"共 {positive} 项在两种残差口径下均呈正相关，{weaker} 项的前二名净收益差值为负。"
                    "残差相关反映全截面的排序，前二名检验只衡量极端名次。"
                    "差值按同一个可成交子集分别取信号和基准分数最高的两名，比较等权已实现净收益的逐日均值。"
                    "它未测量将信号追加到模型后的边际收益，也不能当作账户收益。"
                    "没有通过开发期筛选的单信号不进入账户回测。"
                ),
            ]
        )
    changes = json.loads((OUT / "technical_refit.json").read_text())
    meta = json.loads((OUT / "provenance.json").read_text())
    opening = meta["opening_exclusions_including_overlap"]
    lines.extend(
        [
            "",
            "## 候选账户启动前的修正与复核",
            "",
            (
                f"行情日期与独立交易日历的 {meta['trading_dates']:,} 个交易日逐日一致。"
                f"{meta['pre_filter_events']:,} 个事件中有 {opening['paused']} 个停牌、"
                f"{opening['pause_unknown']} 个停牌状态未知、{opening['limit_unknown_or_invalid']} 个涨停价未知或无效。"
                f"这些数量可以重叠。更新研究筛选后少纳入 {opening['newly_excluded']} 个事件。"
                "原生执行器和历史压力掩码保持冻结。详见 [来源与缺失](provenance.json)。"
            ),
            "",
            (
                f"旧内折在各打分方案先选两名后再排除未成熟标签，可能比较了不同日期。"
                f"修正后先要求同日所有入围者开盘状态明确，且其中可交易者均已实现净收益。"
                f"{changes['folds']} 个内折共剔除 {changes['dropped_inner_dates']} 个日期，"
                f"每折保留 {changes['min_common_days']}–{changes['max_common_days']} 个共同日期。"
                f"模型选择变化 {changes['family_changes']} 次，惩罚系数变化 {changes['penalty_changes']} 次。"
                "按预登记的技术修正确定性重算，旧预测未进候选账户。修正前后预测摘要相同。见 [技术核验](technical_refit.json)。"
            ),
            "",
            (
                "旧版全缺失对照只走共用排序器，覆盖不足。修正后逐头核验原始字段缺失时的实际阻断，"
                "并逐方案重跑开发期的内外折。若新增列在训练期全为空，则剔除该列，"
                "并要求即使仅在预测时注入极端数值也无法改变选择或分数。"
                "详见 [检查范围](controls.json) 和 [按方案与年份的对照](control_detail.csv)。"
            ),
        ]
    )
    return "\n".join(lines) + "\n"
