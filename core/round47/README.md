# Round 47 代码与数据说明

## 核对发布内容

在仓库根目录执行下列命令即可校验本轮发布文件，无需行情或账户数据。

~~~sh
sha256sum -c result/round47/SHA256SUMS
~~~

[原始审计](../../result/round47/audit.json)和[原始交付清单](../../result/round47/delivery.json)保留实验当时的摘要。[发布对照表](../../result/round47/release_files.csv)列出各原件与当前文件的路径、摘要和调整内容。外部字段以只读列标识和中性名称展示。历史账户来源缩写为轮次与实验标识。原始统计表与账户回执的内容未改动。

## 研究流程

| 入口 | 用途 |
|---|---|
| [design.py](design.py) | 登记冻结的模型输入、时间范围和全部实验 |
| [train.py](train.py) 与 [residual.py](residual.py) | 核对历史预测，滚动训练受影响的模型并计算残差 |
| [backtest.py](backtest.py) 与 [direct.py](direct.py) | 生成各方案预测，重算风险系数，运行原生账户 |
| [check_main.py](check_main.py) 与 [history.py](history.py) | 核对历史净值和各年度重置账户 |
| [analysis.py](analysis.py) | 对比只删和只加方案，计算置信区间、校正显著性并验证回执 |
| [report.py](report.py) 与 [summary.py](summary.py) | 从已核验的汇总表生成工作簿和研究报告 |

## 完整复算条件

[run.sh](run.sh) 在原研究环境中执行。需要 Python 3.10 以上、NumPy、pandas、PyArrow、XGBoost、XlsxWriter、openpyxl、ZyQuant 和原生账户引擎。工作树按项目下的 research 子目录布局解析。复算依赖项目内 R7 原始基准与 R35 至 R39 的历史归档，以及同级 R38、R44、R45、R46 工作树对应的历史校验文件、分钟数据和账户记录。

将环境变量 READ_ONLY_PANEL 指向已授权的只读面板目录。导出列、文件权限和哈希须通过冻结的 R45 接口校验。准备好输入后，在仓库根目录执行下列命令。

~~~sh
bash core/round47/run.sh
~~~

每次完整运行都在 result/round47/private 下新建独立目录，避免复用已发布回执。公开文件仅包含研究代码、汇总指标和校验值。原始行情、外部面板、模型缓存、逐日净值及逐笔账本均需在本地另行提供。
