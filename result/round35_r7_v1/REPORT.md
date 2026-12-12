# Round35 前置因子池选择

E0 为原 R7 Baseline V1。E1 只从 Five 删除大单净额占比并重训，Ten 使用原模型。两阶段沿用各自 30 万元初始资金、原交易规则和四档费用。

- E0 完成 8 项原生对账。逐项重训覆盖 27 个头／字段组合。
- 配对影子队列共 2161 个，2159 个成熟。开发期代理与原生静态账户的月差 Spearman 为 0.858。
- 生成阶段状态为 `NO_PILOT_INCREMENT`，登记 1 个公式或修复版本，记录 2 次模型请求。
- 筛选后冻结 0 个新状态公式。路由结论为 `NO_FROZEN_ROUTER`，四费档及对照共产生 288 条比较记录。
- 先导 `state_9a8b85b2b7241277__monthly__fixed` 终值 737,956.49 元，较开发期最佳固定专家及简单对照 -17,730.04 元，选择 E1 的日期数为 0。

2018–2021 为开发，2022–2023 为筛选，2024–2025 为锁定后的历史复核，2026 截至 11 月 30 日为既有数据延伸复核。2026 数据只进入向前回放和事后诊断。

日截面秩 IC 沿用至少三只股票的口径。Top2 和成交样本保留收益分布、覆盖率和样本数。

[单因子年度](factor_head_year_metrics.csv) · [单因子月度](factor_head_month_metrics.csv) · [消融账本](factor_head_ablation_returns.csv) · [配对标签](matured_pair_manifest.json) · [27 项状态消融](factor_state_ablation.csv) · [两专家配对状态](expert_state_effects.csv) · [频率结果](frequency_comparison.csv) · [固定专家](static_expert_comparison.csv) · [纯风险历史对照](risk_only_reference.csv) · [路由决策](router_decisions.csv)
