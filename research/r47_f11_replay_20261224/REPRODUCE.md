# 复核方法

本次复核沿用 [Round 47 候选定义](https://github.com/SelinaMai-source/quant_rounds/tree/6e91d15804a41e5063f7d4ed2a7b8f6b264949cc)及 [8269e4e 版本的原生账户引擎](https://github.com/SelinaMai-source/quant_rounds/tree/8269e4e1f9ca1a7159889f8abf205bd8fd110db5)。[锁定文件](locked.json)保留既有输入摘要。开发归因独立使用 2018–2023 年的历史账户。本分支的公开材料包含账户汇总和工作簿中的每日净值，不包含具体股票、订单、原始行情或模型预测。

## 直接查看

- [原费率和压力情景](metrics.csv)涵盖两个账户、四个费用情景、五个区间。max_dd 以回撤幅度的正值存储，报告和工作簿按负值展示。
- [历史年度重置](archived_cash_resets.csv)每年以 30 万元重新起算，与连续账户的年末持仓不同。
- [配对检验](paired.json)和[成交分组](switches.csv)只比较已锁定的两个方案。[预测与信号核验](verification.json)列出标签成熟日期和两组排序变化。[账本回执](receipts.json)只保留文件摘要和期末持仓数量。

## 授权数据环境

在仓库根目录可执行以下命令验证公开材料，无需行情权限。

~~~sh
sha256sum -c research/r47_f11_replay_20261224/SHA256SUMS
~~~

从头重放需要原研究环境中的授权快照。原生模块按既有目录布局从仓库上两级的项目根目录读取历史研究数据，包含原基准资料、原生行情和逐年样本。仓库同级需有相同版本的分钟因子归档。ROUND47_OUTPUT 可指定原有 Round 47 结果根目录，包含冻结清单、预测、执行计划和日账户。RESEARCH_DATA_ROOT 可指定基准结论及默认归档所在的项目根。以下重放步骤会在工作副本写入新账本和汇总表，应使用单独的工作副本并保留既有锁定文件。

~~~sh
export PYTHONPATH=.:src
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
study=research/r47_f11_replay_20261224
python "$study/preflight.py"
python "$study/books.py"
python "$study/analyze.py"
python research/r47_dev_attribution_20261224/attribution.py
python "$study/workbook.py"
~~~

工作簿生成依赖 openpyxl 与 XlsxWriter。工作簿所需的逐笔配对数据由分析程序在本机生成。冻结配置中记录的原预测、费用、日期和引擎摘要用于核验同一对照关系。
