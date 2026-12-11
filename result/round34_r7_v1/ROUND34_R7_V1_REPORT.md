# Round34 R7 Baseline V1 与 CogAlpha 增量研究

[2026-12-11 完整 E0、输入时点与消融复核](revision_20261211/REPORT.md)

唯一基准为 `R7_FS01122_DUAL90_10_CLEAN`。两个阶段独立以 30 万元空仓开账，沿用原生 Stock 引擎和四档费用。四档费用在两个阶段均按 10 种账本精确通过 Round33 对照。

| 原始费用 | 日期 | E0 终值（元） | 已平仓交易 |
|---|---|---:|---:|
| 第一阶段 | 2018-01-01 至 2025-12-31 | 7,761,997.91 | 2033 |
| 第二阶段 | 2026-01-01 至 2026-11-30 | 300,057.53 | 251 |

第一阶段包含开发和筛选期，连续账户的子区间统计见 `baseline_subperiods.csv`。2026 是既往多轮已查看的历史延伸检验。年、月、费用压力、资金使用、拒单及期末未平仓数据见同目录 CSV。

## Baseline V1 单因子和核心组合

Five 14 项、Ten 13 项逐头使用各自原生标签和共同候选掩码，另诊断 7 项风险层字段。用 2018–2019 年确定单因子方向，2020–2021 年核验方向稳定性，再按 RankIC、分组收益、覆盖率和冗余门槛冻结核心输入。2022–2023 年保留为新增因子与组合筛选期。

- Five 核心输入为 `d1_open_gap`、`fb_close_seal_streak_norm`、`g0_amount_log`、`h1_consistent_buy_ratio`。
- Ten 核心输入为 `d1_open_gap`、`fb_close_seal_streak_norm`、`g_prim_px_vol_corr`、`h1_consistent_buy_ratio`。

[单因子汇总](baseline_single_factor_metrics.csv) · [逐年指标及风险层审计](audit/baseline_single_factors.json)

2022–2023 年独立筛选账户各以 30 万元空仓开账。E0 终值 471,078.03 元，核心账户终值 442,922.35 元。

[筛选期账户对照](audit/core_selection_control.json)

核心账户走 Stock 原生引擎。冻结的新因子组合共 0 个。组合按新增因子数量展开，择时信号对同类日期只触发一次原规则。

| 原始费用 | 核心账户终值（元） | 相对 E0（元） |
|---|---:|---:|
| 2018–2025 | 2,507,389.02 | -5,254,608.89 |
| 2026 年 1–11 月 | 291,256.58 | -8,800.94 |

[两阶段及四档费用组合总表](core_combinations_accounts.csv)

当前没有获得可进入正式组合检验的主组合。

挖掘状态为 **API_RATE_LIMITED**，已记录候选定义 1 个，通过开发评估 0 个，冻结候选数 0。运行记录为 Chat endpoint returned HTTP 429。

[挖掘检查点](audit/search_attempts.json) · [候选与失败记录](audit/trial_ledger.json)

独立机会标签使用 12 万元参考买入预算，截止 2023 年 12 月 31 日，保留合法拒单的现金，并区分无候选和未成熟。结果与原基线采用相同的开盘成交假设。

当前没有模拟观察候选。

[研究参考与筛选诊断](../../configs/round34_r7_v1/research_reference.md)

续跑时在 CoAlpha 用 `.venv/bin/python -m coalpha doctor --gateway-usage` 查看配置和网关用量，再从本检出运行 `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 scripts/run_round34_r7_v1.py --stage all --run-id round34-r7-v1 --resume`。
