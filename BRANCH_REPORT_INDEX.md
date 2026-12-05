# baseline_v5 分支文件索引
## Round32 · R7 新因子与状态对照

- [正式报告](result/round32_r7_v1/ROUND32_R7_V1_REPORT.md) · [会议简报](result/round32_r7_v1/BRIEF_FOR_MEETING.md)。
- 固定 R7_FS01122_DUAL90_10_CLEAN，从 Round31 核验原生账本。检验同发行人可转债残差、已公告解禁压力与市场信息价格延迟。

## Round31 · 同一 R7 的因子与风险诊断

- [正式报告](result/round31_r7_v1/ROUND31_R7_V1_REPORT.md) · [会议简报](result/round31_r7_v1/BRIEF_FOR_MEETING.md)。
- [更正后的 Round30](result/round30_r7_v1/ROUND30_R7_V1_REPORT.md) 是同一 R7 比较基准。历史轮次保留原策略身份与数值。


## 当前研究 · 更正后的 Round30

- [原生 R7 v1 更正结果](result/round30_r7_v1/ROUND30_R7_V1_REPORT.md)，正式参考 R7_FS01122_DUAL90_10_CLEAN / R30R_E0_R7V1。使用双头 90/10、冻结 clean_risk 和 Top2 30%/10%。
- [当前用户版本映射](configs/baselines/aliases.yaml)。独立历史策略线保留自己的别名。
- [Round28](result/round28/ROUND28_REPORT.md)、[Round28.1](result/round28_1/ROUND28_1_REPORT.md) 和 [Round29](result/round29/ROUND29_REPORT.md) 的正式账户使用 v5 相关策略链。[原 Round30](result/round30/ROUND30_REPORT.md) 使用 R1_00_baseline / fs00263。这些历史结果不构成相对 R7 v1 的增量证据。

## 必读文档

- `FINAL_BASELINE_V5.md` — 冻结身份与核验
- `BASELINE_V5_SPEC.md` — 策略圣经
- `FACTOR_REGISTRY.md` / `FACTOR_REGISTRY.csv` — 14/13 因子
- `MODEL_REGISTRY.md` — Five/Ten/XGB/融合/B03/O01
- `BACKTEST_CONTRACT.md` — 窗、资金、费用、指标
- `REPRODUCE.md` — 复现命令与阻断
- `external_dependencies.json` — 非完全自包含声明
- `common_code_manifest.json` — 代码/产物哈希

## 代码

- `core/baseline_v5/` — 冻结契约、parity、不变量测试
- `core/round7/` — 双头训练、融合、clean_risk
- `core/round8/` `core/round9/` — overlay / B03
- `core/round15/` `core/round16/` `core/round16_5/` — O01 veto 与信号
- `core/local_executor.py` / `core/research_sleeve.py` — 正式袖套入口
- `tools/run_baseline_v5.py` / `tools/replay_r7_caliber.py`

## 结果

- `result/replay_r7_caliber/v5_R16_O01/` — **权威 ROUND7_FLAT_5BP**
- `result/round22_3/parity/R223_V5_R16_O01/` — 交叉 parity
- `result/round7/` — 模型与融合产物
- `result/round16/candidates/R16_O01/` — 历史 HISTORICAL_FEE 口径（对照，非正式主锚）
- `result/baseline_v5/frozen_identity.json`

## 长文参考（课题 docs）

- `docs/数据与策略详解.md`
- `docs/一进二策略_多seed集成全流程.md`
- `AGENTS.md`

特征顺序哈希：Five14=`be6c7cf6ff7f7f18bb22bd31340c4a6ca7aebc6dbf0d77c106872e1027128e27`；Ten13=`5627ba42ed47b38334b34c56d2b946fd5cc8f4e84fd745b7814df23d34382c34`。
