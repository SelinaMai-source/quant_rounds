# Round 51 · 三因子底座的第四项增量

[完整研究](result/round51/ROUND51_RESEARCH_REPORT.md) · [精简对照](result/round51/WEEKLY_BRIEF_SUMMARY.md) · [配对差异](result/round51/additive/matched.csv) · [研究实现](core/round51/)

2018–2025 年历史比较中，保留 F02、F15、F18 的 P1 预测，将分钟成交均价的离散程度作为第四项加入排序，年化由 38.63% 提高至 39.93%，去三年化由 19.24% 提高至 21.28%，达标数保持 90/90。2024 和 2025 年均落后，年化差的置信区间包含零。暂列研究候选。

---

# Round 48 · Five 模型分钟因子替换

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
