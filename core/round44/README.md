# Round 44 复核入口

[报告](../../result/round44/ROUND44_RESEARCH_REPORT.md) · [最终裁决](../../result/round44/FINAL_DECISION.md)

- inventory.py 与 features.py 负责源字段、时点、分钟时钟和本地特征。外部观测值仅由 screen.py 的文件读取接口导入。输入为只读目录中的 manifest.json 和三个固定列 date、instrument_id、value，文件权限 0444。目录不允许写入。开发预筛使用日期过滤读取，哈希校验覆盖整个文件。
- screen.py 和 run.py 负责成熟标签投影、接入登记、输入哈希和对照实验。native.py 调用原生头训练、融合、风险与账户模块。stats.py 在同日历上估计配对区间和多重调整。boundary.py 和 report.py 只负责运行后的解释。
- 依赖同一研究项目的历史快照、原始预测与 Round 35 核验过的账户归档。私有原始数据与逐笔文件保存在本机。保留项目原工作树布局，使用当前工作树的 src 和已安装的依赖。图表还依赖 Matplotlib、fontconfig 和 Noto CJK 字体。

在工作树根目录运行，外部目录通过环境变量传给命令行。历史抽查结果已归档，复核冻结契约时请保留原审计快照。运行全过程不会修改生产配置。

```bash
export PYTHONPATH="$PWD:$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m core.round44.features --end 2023-12-31
python -B -m core.round44.run freeze --external-factor-dir "$READ_ONLY_PANEL"
python -B -m core.round44.features --end 2026-07-24
python -B -m core.round44.run accounts --external-factor-dir "$READ_ONLY_PANEL" --workers 12
python -B -m core.round44.boundary
python -B -m core.round44.report
PYTHONPATH="$PWD/src:$PWD" python -B -c 'import first_board_hermes, pytest, sys; sys.exit(pytest.main(sys.argv[1:]))' -q -p no:cacheprovider --basetemp=result/round44/private/test-tmp
```

首次登记与完整原始计算保存在提交 87bcce7816c4ea59131acd0356df4f544439656b。更正只处理原 screening.csv 中两头 IC 均值与同号年数。冻结清单和年度明细原文保留。复核入口要求清单哈希、修订脚本哈希、所有非 IC 列、注册内容与筛选条件吻合，任何其他变化都会终止复核。更正后的权威表为 [screening_verified.csv](../../result/round44/screening_verified.csv)。
