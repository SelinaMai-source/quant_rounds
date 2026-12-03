"""Verified Round29 report and server-side ledger reference."""

from datetime import datetime, timezone
import json
import subprocess

import numpy as np
import pandas as pd

from core.round27.io import write_json, write_text
from core.round28.contract import REPO, STAGES
from core.round28.report import headline, md, operating, percent
from core.round28_1.contract import FLAGS
from core.round28_1.report import check_tests
from core.stock_readonly import sha256_file

from .contract import E0, FEATURES, MAIN


def validate(root):
    index = root / "audit/private_ledger_manifest.csv"
    lines = pd.read_csv(index)
    for row in lines.itertuples(index=False):
        if sha256_file(root / row.server_relative_path) != row.sha256:
            raise AssertionError(f"Round29 book hash changed: {row.server_relative_path}")
    models = pd.read_csv(root / "audit/model_hashes.csv")
    if models["cache_id"].nunique() != len(models):
        raise AssertionError("Round29 duplicate trained cache identity")
    for row in models.itertuples(index=False):
        local = root / "private/models" / row.cache_id
        name = f"xgbranker_{row.year-3}_{row.year-1}_to_{row.year}.json"
        if sha256_file(local / "models" / name) != row.model_sha256 or sha256_file(local / "predictions.parquet") != row.prediction_sha256:
            raise AssertionError(f"Round29 private model or score hash mismatch: {row.cache_id}")
    for stage in STAGES:
        snapshots = json.loads((root / stage / "book_index.json").read_text())
        for row in snapshots:
            folder = root / stage / "books" / row["fee"] / row["experiment"]
            costs = pd.read_parquet(folder / "costs.parquet")
            trades = pd.read_parquet(folder / "trades.parquet")
            sells = costs.loc[costs["side"].eq("sell")].merge(
                trades[["cohort_id", "instrument_id", "exit_quantity", "exit_price"]],
                on=["cohort_id", "instrument_id"], validate="one_to_one")
            rate = np.where(sells["trade_date"].lt("2023-08-28"), .001, .0005) if row["fee"] == "HISTORICAL_FEE_CORRECTED" else .0005
            if not np.allclose(sells["stamp_tax"], sells["exit_price"] * sells["exit_quantity"] * rate, atol=1e-7, rtol=0):
                raise AssertionError("Round29 historical stamp-tax schedule mismatch")
        spa = json.loads((root / stage / "spa.json").read_text())
        if spa["n_alternatives"] != len(MAIN) - 1 or not np.isfinite(spa["observed_statistic"]):
            raise AssertionError("Round29 SPA family incomplete")
        execution = pd.read_csv(root / stage / "cost_attribution.csv")
        shocked = execution.loc[execution["fee"].str.startswith(("S1_", "S2_"))]
        if not shocked["common_buys_with_higher_realized_slippage"].gt(0).all():
            raise AssertionError("Stress not realized in filled prices")
        dd = pd.read_csv(root / stage / "lot_attribution.csv")
        if dd["reconciliation_error_cny"].abs().max() > 1e-5:
            raise AssertionError("Round29 attribution does not foot")
    return len(lines), len(models)


def report(project, root, old):
    checked_books, new_models = validate(root)
    check_tests(root, "tests/test_round29.py")
    read = lambda name: json.loads((root / "audit" / name).read_text())
    fit = read("fit_verification.json")
    feature = read("factor_construction.json")
    stat = read("accounts.json")
    inventory = read("data_manifest.json")
    prelim = read("preregistration.json")
    periods = list(STAGES)
    stats = {phase: pd.read_csv(root / phase / "summary.csv").set_index("experiment") for phase in periods}
    east = pd.read_csv(root / "factors/diagnostic_evidence.csv")
    corr = pd.read_csv(root / "factors/training_correlations.csv")
    historical = stats[periods[0]].query('delta_total_return > 0')
    extension = stats[periods[1]].query('delta_total_return > 0')
    report_body = [
        "# Round29 四个首板前因子的正式增量研究",
        f"**保留 baseline_v5。** 两阶段都有全部 13 个主配置。历史累计收益高于 E0 的候选 {len(historical)} 个，2026 固定延伸期有 {len(extension)} 个。",
        "`CURRENT_BASELINE_CHANGED = FALSE` · `PRODUCTION_CONFIG_CHANGED = FALSE` · `AUTO_PROMOTE = FALSE`",
        f"实际运行 {stat['new_main_books']} 套主账本，{stat['conditional_books']} 套条件账本，校验 {checked_books} 个账本文件。真实新增 {new_models} 个种子模型，按输入与输出哈希复用 {fit['reused_seed_fits']} 个 E0 种子模型。"
        f"两阶段各从 30 万空仓开始，2026 的训练信号只来自 2023–2025，最新成熟日 {fit['2026_max_label_maturity'][:10]}。同折候选与 E0 的训练及预测掩码一致。",
        f"新模型的 {fit['seed_groups']} 个 Head、年折、变体组合中，有 {fit['seed_groups_with_exact_file_equality']} 组五种子预测文件哈希完全相同。"
        f"E0 的净值、成交、拒单和费用按两个阶段和四种费用重放，并逐行与 Round28 核对一致。",
        "## 数据与冻结",
        f"使用 {inventory['first_session']} 至 {inventory['end_session']} 的 Hermes 日线、真实历史涨跌停、停牌、上市/退市、后复权和原始股本公告。沪深市场池独立于首板候选，覆盖 {feature['full_market_daily_sessions']} 个交易日，包含 {feature['historically_delisted_securities_encountered']} 只历史退市证券。"
        f"必要字段覆盖低于 95% 的市场日有 {feature['market_days_below_95pct']} 个，仅发生在 2013-01-04 的历史缓冲起点，该日的市场变量保留缺失。复用已核验归档，新增远程下载 {inventory['new_remote_downloads']} 次。"
        "后复权比值须与当日参考昨收的公司行动口径一致，停牌和缺失列不作为有效收益或换手。",
        f"预注册 SHA256 为 `{prelim['sha256']}`。四个窗口全部止于 D−1。G1 使用流通股本换手率和固定 252 日回归，G2 是固定 60 日的市场控制简化，G3 使用固定 10 日显著性平均秩，G4 是固定 20 日换手 CV。"
        "它们都是一进二事件适配。G1 的 c 系数刻画收益延续对放量的敏感度。G2 只控制等权市场收益。G3 删去首板日，G4 使用短周期流通盘换手波动。"
        "D+1 开盘缺口仍属于 OPEN_INFORMATION，正式账户沿用同开盘报价和日线成交边界。",
        "[数据清单](audit/data_manifest.json) · [逐日市场覆盖](audit/market_coverage_daily.csv) · [预注册](audit/preregistration.json) · [模型哈希](audit/model_hashes.csv) · [期限末 pending](audit/pending_labels.csv)",
    ]
    for stage, (start, end) in STAGES.items():
        folder = root / stage
        sub = stats[stage].reset_index()
        spa = json.loads((folder / "spa.json").read_text())
        report_body.extend([
            f"## {start} 至 {end}",
            headline(sub),
            operating(sub),
            f"实际首末交易日 {sub.iloc[0].start_session} 至 {sub.iloc[0].end_session}，日收益 {int(sub.iloc[0].daily_returns)} 个。Hansen SPA 覆盖 {spa['n_alternatives']} 个预注册候选，"
            f"统计量 {spa['observed_statistic']:.3f}，一致 p 值 {spa['p_values']['consistent']:.4f}。配对循环分块使用 20 日块和 5,000 次重复。",
            f"[指标及费用]({stage}/cost_scenarios.csv) · [逐年]({stage}/yearly_returns.csv) · [逐月]({stage}/monthly_returns.csv) · [每日净值]({stage}/daily_nav.csv) · "
            f"[净值图]({stage}/nav.png) · [回撤图]({stage}/drawdown.png) · [现金归因]({stage}/lot_attribution.csv) · [Bootstrap 和 Holm]({stage}/paired_bootstrap.csv)"
            f" · [SPA]({stage}/spa.json) · [经济门]({stage}/economic_gate.csv) · [集中度]({stage}/concentration.csv)",
        ])
    first, last = periods
    gates = pd.read_csv(root / last / "economic_gate.csv").set_index("experiment")
    boot = pd.read_csv(root / last / "paired_bootstrap.csv").set_index("experiment")
    filled = pd.read_csv(root / last / "trade_attribution.csv").set_index("experiment")
    conc = pd.read_csv(root / last / "concentration.csv").set_index("experiment")
    report_body.append("## 每因子判断")
    for fid, name in FEATURES.items():
        history_rows = stats[first].loc[stats[first]["factor"].eq(fid)]
        future = stats[last].loc[stats[last]["factor"].eq(fid)]
        by_future = str(future["delta_total_return"].idxmax())
        by_history = str(history_rows["delta_total_return"].idxmax())
        case = future.loc[by_future]
        historical_rank = history_rows.loc[by_history]
        f = filled.loc[by_future]
        c = conc.loc[by_future]
        g = gates.loc[by_future]
        b = boot.loc[by_future]
        comp = east.loc[east["factor"].eq(fid) & east["pool"].eq("FORMAL_MASK") &
                        east["head"].eq("ten") & east["stage"].eq(last)].iloc[0]
        maxrho = corr.loc[corr["factor"].eq(fid) & corr["nearest"], "fold_abs_rho"].max()
        result = "不支持" if future["delta_total_return"].max() <= 0 and history_rows["delta_total_return"].max() <= 0 else "仅供继续观察"
        report_body.append(
            f"**{fid} `{name}`，{result}。** 历史最接近 E0 的头为 {historical_rank['head']}，ΔCAGR {percent(historical_rank.delta_cagr, True)}。"
            f"2026 最接近 E0 的头为 {case['head']}，Δ累计 {percent(case.delta_total_return, True)}，ΔSharpe 95% 区间 "
            f"[{b.delta_sharpe_p025:+.3f}, {b.delta_sharpe_p975:+.3f}]。正式 Top1/Top2 买入身份分别改变 {int(f.top1_filled_changes)}/{int(f.top2_filled_changes)} 个。"
            f"加买入滑点 10/20bp 后相对期末财富 {percent(g.relative_wealth_S1_BUY_PLUS_10BP, True)}/{percent(g.relative_wealth_S2_BUY_PLUS_20BP, True)}，"
            f"去掉贡献最高两个月 {c.largest_positive_months} 后相对对数财富 {percent(c.excluding_two_best_months_log_delta, True)}。"
            f"2026 正式 Ten 候选覆盖 {percent(comp.factor_coverage)}，原始/控制后 RankIC {comp.raw_ic:+.4f}/{comp.conditional_ic:+.4f}，"
            f"条件有效 {int(comp.conditional_days)} 天。原列训练折最大 |ρ| {maxrho:.3f}。")
    report_body.extend([
        f"条件变体触发 {stat['conditional_variants']} 个，扩展候选家族规模 {stat['main_families'] + stat['conditional_variants']}。"
        "2026 的跨年份集中度门为 NOT_APPLICABLE。检验针对已冻结的账户路径，2026 为已经审阅过的延伸期。",
        "[两种样本池的 IC 和覆盖](factors/diagnostic_evidence.csv) · [逐年](factors/diagnostic_evidence_year.csv) · [逐月](factors/diagnostic_evidence_month.csv) · "
        "[已有因子与 OOF 冗余](factors/old_scores_controls_library_correlations.csv) · [尊重同值的分位与 Top-tail](factors/quintiles_stage.csv) · "
        "[G3 买入前后](factors/G3_pre_after_buy_ic.csv) · [因子有无覆盖与实际成交](factors/account_factor_coverage.csv)",
        "文献依据与项目适配见预注册公式。[Llorente 等](https://www.nber.org/papers/w8312) · [Lin 等](https://doi.org/10.1016/j.jbankfin.2023.106818) · "
        "[Lu 等](https://doi.org/10.1016/j.ribaf.2026.103623) · [Cosemans 与 Frehen](https://pure.eur.nl/ws/files/47705178/Repub_134044.pdf) · "
        "[Chordia 等](https://www.sciencedirect.com/science/article/pii/S0304405X00000805) · [Barinov](https://www.sciencedirect.com/science/article/pii/S0378426615001600)",
        "[复现](REPRODUCE.md) · [服务器私有账本定位、行数与哈希](audit/private_ledger_manifest.csv)",
    ])
    headline_md = "\n\n".join(report_body) + "\n"
    write_text(root / "ROUND29_REPORT.md", headline_md)
    write_text(root / "REPRODUCE.md", """# Round29 复现

依赖服务器的原 Round28 档案及 Round28.1 的纯诊断价格段，复用已有 ZyQuant 2.0.10、XGBoost 3.3.0、arch 和研究数据。

```bash
cd '/home/mxy/Stock/课题/一进二策略/research/round29_publish'
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python scripts/run_round29.py --resume --workers 14
```

使用 `--through data|features|train|backtest|analysis|report` 可分段运行。加 `--publish` 可正常提交并推送 Round29。账户及模型在服务器 `result/round29/`。
""")
    source_sha = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "origin/round28.1"], text=True).strip()
    write_json(root / "audit/report_verification.json", {"status": "COMPLETE", "round28_1_base": source_sha,
               "utc": datetime.now(timezone.utc).isoformat(), "report_sha256": sha256_file(root / "ROUND29_REPORT.md"),
               "verified_private_files": checked_books, "verified_new_fits": new_models, **FLAGS})
