# Round 47 · F11 开板次数替换复核

[连续账户报告](research/r47_f11_replay_20261224/README.md) · [Excel 净值图与分年明细](research/r47_f11_replay_20261224/F11_2024-2026.xlsx) · [开发期归因](research/r47_dev_attribution_20261224/README.md) · [复核方法](research/r47_f11_replay_20261224/REPRODUCE.md)

2024 年初至 2026 年 7 月 24 日，F11 仅在 Five 用开板次数替换五日涨幅。两组从 30 万元空仓启动，跨年连续持仓。

| 方案 | 期末资产（元） | 年化收益 | 夏普 | 最大回撤 | 已平仓 |
|---|---:|---:|---:|---:|---:|
| R7 | 1,619,623.08 | 93.36% | 2.3310 | −20.31% | 698 |
| F11 | 1,749,476.33 | 99.28% | 2.4040 | −19.10% | 700 |

夏普差为 +0.0730，95% 区间为 [−0.2309, +0.3341]。历史选优已使用该段数据，结果仅作冻结方案复核。正式基准仍为 R7。本次独立复核未启用 Round 48 的任何新候选。

---

## Round 48 · Five 模型分钟因子替换

[完整报告](result/round48/ROUND48_RESEARCH_REPORT.md) · [裁决](result/round48/FINAL_DECISION.md) · [研究代码](core/round48/) · [开发期锁定结果](result/round48/development_lock.json)

**保留 R7，后续账户检验未开启。** 本轮只更换 Five 的一个输入。Ten 保留原有 13 列和全部预测。预先限定四个方案，其中两个满足输入条件。两项实测的开发期 Sharpe 都低于基准。

| 2018–2023 | Sharpe | 年化 | 最大回撤 | 年度胜/负/平 | 置换排名 |
|---|---:|---:|---:|---:|---:|
| R7 | 1.2868 | 29.79% | −25.42% | — | — |
| F11 历史参照 | 1.3072 | 30.42% | −21.67% | 3/3/0 | — |
| C1 替换五日涨幅 | 1.2449 | 27.99% | −26.79% | 3/3/0 | 26/51 |
| C2 替换尾盘量比 | 1.2574 | 29.01% | −24.70% | 1/5/0 | 39/51 |

唯一通过预筛的触板前成交额突增因子，在 808 个有效配对上的方向胜率为 52.72%。C1 中两侧都成交但换股的 72 对交易平均净收益提高，单边成交的交易却不利于候选。C2 的 70 对换股平均净收益从 +1.17% 降至 −0.16%。

## 数据与检验

- [筛选表](result/round48/screen.csv) · [逐年覆盖率](result/round48/coverage.csv) · [与原 14 列的相关性](result/round48/correlations.csv)
- [冻结方案](result/round48/frozen_manifest.json) · [121 份账户摘要](result/round48/accounts.csv) · [F11 同期参照](result/round48/prior_dev.csv)
- [同名次换股](result/round48/slot_attribution.csv) · [共同及单边成交](result/round48/completed_trades.csv) · [成对检验](result/round48/development_inference.csv)
- [预注册提交](https://github.com/SelinaMai-source/quant_rounds/commit/1052ada6576f3a35b9741e69f7cee36c3a372ef1) · [开发锁提交](https://github.com/SelinaMai-source/quant_rounds/commit/a4d26bd5c479e48b13c2fb7da46cf944df435e5f)
