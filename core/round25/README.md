# Round 25 走步研究

本目录比较冻结基准、手工特征、模型消融和只读外部信号。全部执行沿用既有账户引擎和费用。生产配置不变，任何通过者都需要人工复核。

## 证据和边界

- 预注册提交 `faa10bc` 锁定 [假设、样本和判定](../../result/round25/frozen_manifest.json)。提交 `b35b411` 和 `f252f4c` 分别在计算前登记开发期高开归因及特征重叠诊断。[试验登记表](../../result/round25/multiple_testing_registry.csv) 保留失败与受阻项。
- 2018–2026 按年更新，内折用上一年下半年，严格要求进入训练的标签在拟合日前成熟。2024 年起的留出期只对本轮研究选择锁定，历史基线项目曾观察这些年份。外部信号的 2018–2023 年覆盖发现期。
- 沿用冻结数据的信号截止日 2026-06-01，净值截至 2026-07-24。此间 38 个交易日无新信号，保留原账户连续盯市，不插值。跳空与假设交易同在开盘时点，实际可得性与冲击成本仍需单独核实。
- 公开文件限于研究代码、哈希与汇总。历史依赖、真实行情和逐笔交易不随代码发布，完整实测需要已配置的只读研究环境。计算输出中的预测、逐笔成交、日净值和中间值仅存于本地 `.private/`。

## 技术复核

首次内部拟合后，在打开任何候选账户前，提交 `35c9a9b` 和 `6faf10b` 分别冻结 [共同样本和全路径测试](../../result/round25/technical_addendum.json) 与 [日期、成交及回执核验](../../result/round25/evidence_addendum.json)。二者不改变研究假设和经济门。旧结果保留在 `f9774bd`，候选账户只能使用修正后重算且绑定有效的预测。

- 内折先按整日审查。候选开盘状态必须已知，全部可交易者必须在截止日前实现净收益。每个系数与模型使用完全相同的日期，逐折数量与日期哈希可查。
- 两个原始预测头分别测试必需字段全部缺失的实际阻断。新增列若在训练中全空，拟合前将其剔除，避免占用列抽样名额。逐方案重跑内外折，先将新增列置空，再仅向预测端注入极值，分数和选择必须完全一致。手工特征与仅外部信号方案对照基准，内部模型方案对照各自原预测，完整组合对照内部择模。
- 研究掩码要求已知有效涨停价、有效开盘、非停牌和未开盘涨停。压力 S3R 保留历史做法，只移除原先前两名中的开盘涨停者，替补约束在终验时另行统计。
- 账户回执记录预测文件、输入摘要、冻结配置、研究代码与执行器的 SHA256。终验独立重算这些标识，同时验证历史经济门的数值与每项布尔判定。配对区间只作诊断。DSR 评估绝对表现，无法单独证明相对增量。

## 模块

| 模块 | 用途 |
|---|---|
| `data.py` | 从既有快照读取真实交易日、涨停和开盘状态并按事件键对齐。停牌和缺失不补交易。 |
| `features.py` | 同日分位和相对第二名差值，成熟队列按观测日聚合后的滞后市场状态，高开与支撑背离。 |
| `models.py` | 双头排序、固定五种子实验、可交易清洗、按日分组的衰减权重、非对称回归、异构融合、左尾惩罚及内折选择。 |
| `screen.py` | 只读验签、开发期四道门和组内等权分位合成。通过项每组最多合成一列，缺少任何成员时不重分权重。 |
| `accounts.py` | 调用原生执行器，先验证冻结基准的七个场景，再统一评估候选。 |
| `controls.py` | 运行全缺失、行序打乱、同日特征置换及标签扰动。 |
| `diagnostics.py` | 比较开发期成交限制、亏损尾部、仓位贡献和基准列重叠，结果不用于筛选。 |
| `stats.py` | 逐账户验签，执行经济门、配对块重抽、DSR、留出期和压力联合裁决。 |

## 复现

参考环境为 Python 3.13.13、ZyQuant 2.0.10、NumPy 2.2.3、pandas 2.3.3、PyArrow 24.0.0、SciPy 1.18.0、XGBoost 3.3.0、LightGBM 4.6.0 和 pytest 9.1.1。使用支持 fork 的 Linux 环境。入口将每个模型进程限制为单线程。设置 `HISTORICAL_RESEARCH_ROOT` 指向含原始只读依赖、输入与基准账户证据的安装根目录。入口优先加载当前分支研究代码，历史安装仅提供既有路径配置和缺少的共享模块。

在独立工作区的仓库根目录按顺序执行。运行前核对 [输入指纹](../../result/round25/provenance.json)。保留历史只读归档。开发期筛选收据一经写入，任何输入哈希、试验次数或选择变化都会终止重放。

```bash
python -m pytest -q -p no:cacheprovider --basetemp=.private/tests
python tools/run_round25.py data
python tools/run_round25.py models --mode internal --jobs 8
python tools/run_round25.py accounts --mode anchor --jobs 7
python tools/run_round25.py diagnostics
python tools/run_round25.py controls --mode internal
python tools/run_round25.py screen --external-factor-dir "$EXTERNAL_FACTOR_DIR" \
  --structure-attempts "$STRUCTURE_ATTEMPTS" --risk-attempts "$RISK_ATTEMPTS"
```

`EXTERNAL_FACTOR_DIR` 必须位于仓库外。其 `structure` 和 `risk` 两个子目录各包含只读 `manifest.json` 数组及逐项只读 `<factor_id>.parquet` 文件。每项只含 `factor_id` 和 `sha256` 两个 64 位小写十六进制字符串。文件字段按顺序为 `date`、`instrument_id`、`value`，日期和标的联合唯一，数值越高越优。拒绝符号链接、写权限、附加字段、重复标识、意外文件及摘要不符。无产出提供空数组。两个次数参数为各批次全部生成尝试，含失败和去重项。交付的各值记录详见筛选明细，DSR 在组计数中仅计一次。

若 `external_screen.json` 中任一组的 `passed` 非空，再运行下列三步。若两组均为空，两个外部候选均标为受阻。

```bash
python tools/run_round25.py models --mode external --jobs 8
python tools/run_round25.py controls --mode external
python tools/run_round25.py accounts --mode external --jobs 8
```

最后批量打开内部账户并计算全部裁决。统计脚本核对行情日期、费用、账户指纹、控制组完整性和基准锚点。

```bash
python tools/run_round25.py accounts --mode internal --jobs 8
python tools/run_round25.py stats
```

输出位于 `result/round25/`。优先阅读 `ROUND25_RESEARCH_REPORT.md`、`FINAL_DECISION.md` 和 `decision.json`，并按需要查看每个独立方案的逐年表现、七个情景的三个样本切片、配对区间、DSR 及经济门逐项结果。
