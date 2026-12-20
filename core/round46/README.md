# Round 46 · 复核入口

[两页候选对比](../../result/round46/CANDIDATE_BRIEF.pdf) · [完整结果](../../result/round46/ROUND46_RESEARCH_REPORT.md) · [结论与优缺点](../../result/round46/FINAL_DECISION.md)

## 数据依赖

从当前工作树根目录执行。需要本地授权的研究快照、原生执行环境与历史回执。只在本轮的私有目录本地保存账户和证券层记录。

- 原始行情、训练和预测键、风控面板及双头分数由原生数据清单核对。主数据和成交撮合复用既有的 Round 7 接口与原始引擎。阶段二物理估值截止日为 2026 年 7 月 24 日。
- `hhi.py` 按原日线快照重建事件前 20 个活跃交易观测的换手集中度。依赖历史归档及同级工作树 `round38_factor_v3`。分钟开板次数取自同级 `round44_r7_v1_intraday_pure_factors` 已验签面板，开发期另一份物理截断快照逐值核对。
- 只读外部导出目录必须从命令行传入。目录不可写，清单和指定文件模式为 0444。仅解码指定的 `date, instrument_id, value` 文件，核对清单与文件的已知 SHA-256、字段、数据类型、键、覆盖和日期范围。没有密钥或网络调用。
- 历史对比读取同级 `round45_r7_v1_null_audit_and_hf_head`、Round 38 及扩展研究的原始账本和已发布汇总。只用于已公布路径复核。它们没有参与拟合或候选选择。

## 顺序执行

`READ_ONLY_PANEL` 指向授权的只读导出目录。三组计算均再次核对同一份锁，运行顺序不改变候选。只生成结果表时可从已核验的账户开始执行验证和分析步骤。

~~~bash
umask 077
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m core.round46.protocol --external-factor-dir "$READ_ONLY_PANEL"
python -m core.round46.run hf --workers 14 --external-factor-dir "$READ_ONLY_PANEL"
python -m core.round46.run pair --workers 11 --external-factor-dir "$READ_ONLY_PANEL"
python -m core.round46.run ridge --workers 10 --external-factor-dir "$READ_ONLY_PANEL"
python -m core.round46.verify
python -c 'from core.round46 import history,diagnostics,statistics; history.run(); diagnostics.run(); statistics.run()'
python -m core.round46.report
python -m core.round46.plot
python -m core.round46.brief
PYTHONPATH="$PWD/src:$PWD" python -c 'import first_board_hermes,pytest,sys; sys.exit(pytest.main(sys.argv[1:]))' -q -p no:cacheprovider --basetemp=result/round46/private/test-tmp
~~~

## 阅读证据

| 模块 | 核验对象 |
|---|---|
| protocol | 登记的 417 条路径、904 份账户、种子、样本和来源指纹 |
| hf、ridge、signals | 双列排序头、两份独立残差等权、三列联合拟合、变换前缀及日内置换 |
| run、verify | 调用历史原生引擎，核验每份账户的交易日历、每日资产、信号和对照 |
| statistics | 888 个统计账户的分期指标、置换、独立年度、置信区间及多重比较。16 个全空及扰动账本只供验收 |
| diagnostics、history | 历史账户同截止日比较和按日对数增长归因，不参与选择 |
| report、plot、brief | 复用上一轮的验收函数。冻结报告含对当前结果的人工解读，叙述仅适用于本次清单。图形使用 Matplotlib，中文 PDF 使用 PyMuPDF |

本轮窗口早已被观察。后续研究应独立登记，不在原清单内替换因子或权重。
