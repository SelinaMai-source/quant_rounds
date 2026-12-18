# 换手峰值与集中度的补充检验

本研究只使用 2018–2023 年基准候选与同一时期的原生 S0 账户，2017 年只用于预热。受用户提供的文章启发，将功能近邻比较移到已有候选池。试验于提交 `7b7f760` 预注册，全部结果均不可晋级。

1. 从快照直接取得供应商日换手率。按每个标的最近 20 个非停牌、有成交观测滚动，含信号日。缺失、负值和可得日滞后会使所在窗口无效。跨停牌不填零。
2. `HHI20` 为日换手占比平方和的负值，`TSC20` 为最大换手除以均值的负值。`RESID20` 在每日候选截面用常数与 HHI20 分位解释 TSC20 分位，取回归残差。有效样本少于三只、变量无变动或残差无变动则留空。
3. 以基准分位的 90% 加新信号分位的 10% 排序，仅重排有值标的获配的原分数。每日分数集合和按名次的仓位系数保持不变。缺失标的保持原分数与名次。若同分导致缺失名次变化，整日沿用基准。
4. 账户的成交、退出和费用全部交由原执行器。按日同步配对重抽样 5,000 次，每块 20 日。使用居中自助分布计算单侧 p 值，并按预注册的三项假设作 Holm 校正。年度表只作描述。

从已配置的 Linux 研究环境在仓库根目录执行，`HISTORICAL_RESEARCH_ROOT` 指向历史只读安装目录。需有基准预测、按名次的仓位、基准原生净值、ZyQuant 快照及原生执行器依赖。受限数据均留在本地，未随代码发布。

```bash
python -m pytest -q core/round25_turnover -p no:cacheprovider
python core/round25_turnover/run.py inputs
python core/round25_turnover/run.py accounts
python core/round25_turnover/run.py analysis
```

[预注册](../../result/round25_turnover/frozen_manifest.json) · [研究结果](../../result/round25_turnover/REPORT.md)
