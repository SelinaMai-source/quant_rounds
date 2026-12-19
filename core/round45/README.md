# Round 45 复核入口

本目录只做一次冻结基准下的纯因子试验。查看[结论](../../result/round45/FINAL_DECISION.md)、[研究报告](../../result/round45/ROUND45_RESEARCH_REPORT.md)和[逐种子结果](../../result/round45/ALL_CONTROLS.md)。

## 数据和运行范围

从当前工作树根目录执行。需要原生研究环境、只读的历史数据快照和归档工作树。公开的聚合结果不包含原始行情、逐笔成交、因子值、外部定义或模型二进制。

- 历史训练、预测、行情和风险快照由 `core.round44.native` 按数据版本、原始分数和执行模块哈希核对。原始 R7 日账本、已卖交易与费用另行核验。
- 本地分钟面板取自同级工作树 `round44_r7_v1_intraday_pure_factors/result/round44/private`，全期与开发期前缀必须逐值一致。需要先前的 S0 和 SHUFFLE 日账本与排序快照，以便逐值复核。
- 通过环境变量 `READ_ONLY_PANEL` 向命令行传入绝对路径。目录必须只读，清单和数值文件模式为 0444。核验已知清单 SHA-256、文件 SHA-256、行数、窗口及唯一键。只允许三列 `date, instrument_id, value`。完整清单通过审核后仅使用两列指定输入。这是哈希完整性核验。
- 无需网络凭证。运行产物中只有聚合表、图和哈希回执可以进入版本库。完整账本保存在本轮忽略目录 `result/round45/private`。

~~~bash
umask 077
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m core.round45.protocol --external-factor-dir "$READ_ONLY_PANEL"
python -m core.round45.run residual --workers 23 --external-factor-dir "$READ_ONLY_PANEL"
python -m core.round45.run hf --workers 11 --external-factor-dir "$READ_ONLY_PANEL"
python -m core.round45.report
python -m core.round45.plot
PYTHONPATH="$PWD/src:$PWD" python -c 'import first_board_hermes,pytest,sys; sys.exit(pytest.main(sys.argv[1:]))' -q -p no:cacheprovider --basetemp=result/round45/private/test-tmp
~~~

## 代码与证据

| 文件 | 核验内容 |
|---|---|
| protocol.py | 先冻结完整登记表与输入身份。已存在的契约逐字节比对。 |
| hf.py | 固定七列的年度训练、各年度的成熟标签、种子和掩码哈希。 |
| signals.py | 原始分数、置换、前缀扰动、固定倍率及并列对照。 |
| accounts.py | 调用历史原生执行器。逐个核验缓存、估值日、成交和费用。 |
| verify.py | 验收 1,724 个账本回执，检查固定倍率和防泄漏对照。 |
| statistics.py | 主检验、置换分布、两档家族校正和独立年度。 |
| attribution.py | 预先约定顺序的归因。另列融合分数并列敏感性。 |
| concentration.py | 事后按日对数收益差衡量贡献集中度，不参与选择。 |
| report.py 与 research.md.in | 计算决策门槛，组装本文档对应的冻结快照研究报告。 |
| plot.py | 只读聚合 CSV 绘制两阶段置换分布图。 |

独立复跑先保留初次的两个回执、变化天数、核心统计表和验证记录到本轮私有目录的 `first_pass`，将初次账户缓存一并移入该目录。第二次运行改用不同的并行度，逐一核对信号、倍率和每日净值文件。执行代码的格式更新会改变缓存标识，运行耗时会改变元数据，经济结果的哈希必须完全一致。只有检测到初次证据目录时才会重新生成双次运行比对报告。
