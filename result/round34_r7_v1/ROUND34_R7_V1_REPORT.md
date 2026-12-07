# Round34 R7 Baseline V1 与 CogAlpha 增量研究

唯一基准为 `R7_FS01122_DUAL90_10_CLEAN`。两个阶段独立以 30 万元空仓开账，沿用原生 Stock 引擎和四档费用。四档费用在两个阶段均按 10 种账本精确通过 Round33 对照。

| 原始费用 | 日期 | E0 终值（元） | 已平仓交易 |
|---|---|---:|---:|
| 第一阶段 | 2018-01-01 至 2025-12-31 | 7,761,997.91 | 2033 |
| 第二阶段 | 2026-01-01 至 2026-11-30 | 300,057.53 | 251 |

第一阶段包含开发和筛选期，连续账户的子区间统计见 `baseline_subperiods.csv`。2026 是既往多轮已查看的历史延伸检验。年、月、费用压力、资金使用、拒单及期末未平仓数据见同目录 CSV。

挖掘状态为 **BLOCKED_API_PRICING**，实际候选数 0，冻结候选数 0。阻塞原因见 `audit/mining_status.json`。

独立机会标签使用 12 万元参考买入预算，截止 2023 年 12 月 31 日，保留合法拒单的现金，并区分无候选和未成熟。结果与原基线采用相同的开盘成交假设。

当前没有模拟观察候选。

[研究参考与筛选诊断](../../configs/round34_r7_v1/research_reference.md)

续跑时在 CoAlpha 用 `.venv/bin/python -m coalpha doctor --probe-api` 核验模型和计费，再从本检出运行 `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 scripts/run_round34_r7_v1.py --stage all --run-id round34-r7-v1 --resume`。
