# 第 50 轮 · 收盘因子的单项增量

[研究报告](../../result/round50/ROUND50_RESEARCH_REPORT.md) · [精简对照](../../result/round50/WEEKLY_BRIEF_SUMMARY.md) · [开发期封存](../../result/round50/development_lock.json)

## 实验设计

| 模块 | 作用 |
|---|---|
| `simple_daily.py` | 在交易所日历上构造四个跨日指标。只取截至信号日已发生的历史溢价。 |
| `check_daily.py` | 按证券与事件日独立逐笔复核，含首尾日期、停牌和不完整窗口。 |
| `simple_micro.py` | 核验 240 个分钟时段、可用时点和事件键，区分首次触板和首封。 |
| `study50.py` | 锁定开发数据和参数，校验只读输入，对四列原有因子逐一计算相关性。 |
| `fit50.py` | 各年度只训练一次固定的 150 颗种子，提取三组不同规模的集合预测。 |
| `book50.py` | 执行同一 U1 原生账户，以前两组共 180 条路径和 1 条固定十种子路径分别复核。 |
| `replay50.py` | 对十种子账户使用原调度重新生成账本，核对全部选股、净值、成交、费用和拒单。 |
| `lock50.py` | 核对模型、净值摘要和种子配对，按预先固定的准入门槛封存名单。 |

输入为第 49 轮冻结的基础事件、行情和原执行环境。基础面板只投影事件键、F02、F15、F18、F20 以及训练所需的成熟标签和退出日期。外部列只通过命令行读取。目录须在仓库外且只读，文件模式为 0444。`manifest.json` 中 `factors` 数组要求 `short_id`、`file`、`sha256`、`oriented` 四项，其中 `oriented` 必须为真。每个值文件仅有 `date, instrument_id, value`，按日和证券唯一。逐行组检查日期后再读取数值。

## 复现开发期

在独立工作目录中使用本分支的代码、配置和以往各轮资料。第 50 轮结果目录应为空，已发布的原件保留作核对。设置 `TOP` 为授权研究根目录，`RO_INPUT` 指向只读交接目录。训练使用 XGBoost 3.4.1。保持历史工作树只读。

```bash
set -eu
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$TOP:$TOP/../../src:$PWD/core/round49"
A=core/round50
O=result/round50
D="$TOP/research/round49_additive_core_expansion/result/round49/private"
S="$TOP/../../data/datasets/hermes-cn-a-2010-20260724-v7-all-features"
mkdir -p "$O/private"
python "$A/simple_daily.py" --snapshot "$S" --base "$D/base.parquet" --out "$O"
python "$A/check_daily.py" --snapshot "$S" --out "$O/summary_daily.json"
python "$A/simple_micro.py" --out "$O/private"
cp "$O/private/simple_micro_audit.json" "$O/"
cp "$O/private/simple_micro_coverage.csv" "$O/"
python "$A/study50.py"
python "$A/fit50.py"
python "$A/book50.py" local
python "$A/replay50.py" local
python "$A/fit50.py" --external-factor-dir "$RO_INPUT"
python "$A/book50.py" external
python "$A/replay50.py" external
python "$A/lock50.py"
python "$A/ledger_review.py"
```

全量测试还需 DuckDB 1.4.3，使用 `PYTHONPATH=".:src:core/round49:core/round50:$TOP/../../src" python -m pytest -q -p no:cacheprovider`。固定十种子是确定性预测。单颗与五十颗的随机打散均使用 735100 至 735129，转为配对时保持底座、参数、批次和打散序号一致。所有原始值和逐日账本只保存在本地。
