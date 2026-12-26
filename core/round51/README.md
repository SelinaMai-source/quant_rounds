# 第 51 轮 · 第四因子的两种接入方式

[研究报告](../../result/round51/ROUND51_RESEARCH_REPORT.md) · [结果摘要](../../result/round51/WEEKLY_BRIEF_SUMMARY.md) · [原始筛选](../../result/round51/development_lock.json) · [后续历史比较](../../result/round51/additive/lock.json)

## 比较对象

A 组用 F02、F15、F18，B 组用 F02、F15、F20。两组分别用 P1 和 P2。进阶研究聚焦 A 组 P1，保持三列模型、订单日历和费用不变。所有新输入均限买入前已知信息。未使用开盘后的价量作为当次买入依据。无生产变更。

| 模块 | 任务 |
| --- | --- |
| `study51.py` | 读取冻结键、物理开发时钟、种子、三列底座、晋级顺序 |
| `daily51.py`、`import51.py` | 复核跨日量价公式、验证外部只读三列文件和清单 |
| `alt51.py`、`bridge51.py` | 交易所两融日档、单日龙虎榜、修订限制、缺失状态及合并 |
| `fit51.py`、`cache51.py` | 按成熟日期训练前三年的排序模型，复用已逐一核验的同输入、同模型种子结果 |
| `book51.py`、`replay51.py` | 在同一原生账户上执行 90 条打散路径与 1 条十种子路径，按标准调度复查 |
| `costs51.py`、`flow52.py`、`context51.py` | 分钟成本、订单金额分组和同日事件股历史联动，均属本轮自建 |
| `supplement51.py` | 新特征先测十种子。未过门即止步，合格项再执行全部 90 个配对账户 |
| `lock51.py`、`attribution51.py` | 核验并锁定全部开发期比较、冷启动、入选名单，归因逐年差异 |
| `prepare51.py`、`validate51.py` | 只允许锁定名单，分别运行 2018–2025 连续账户和 2024–2026 年 7 月独立账户 |
| `additive51.py`、`pressure51.py`、`distribution51.py` | 后续研究采用冻结排名加一项连续分位，新增隔夜承接与成交分布假设 |
| `compare51.py`、`replaybase.py`、`proof51.py` | 验证所有原始分数，按第二份独立清单进行八年历史比较和配对区间估计 |
| `report51.py` | 研究报告与摘要 |

## 复现环境

需要有权使用的本地原生账户、交易日历、行情快照、分钟档案、冻结事件键与历史分数。仓库只保留研究实现与汇总，无法仅凭公开文件还原原始行情。使用归档环境的 Python 3.13、XGBoost 3.4.1、DuckDB 1.4.3、pandas、NumPy 和 PyArrow。模型参数、数据指纹、种子和会计口径见 [协议](../../result/round51/protocol.json)。

以下为独立研究副本的运行顺序。TOP 指向本地研究数据根目录，SNAP 指向冻结日线快照。DAILY_REF 是用来核验历史公式的四列归档。MARKET、EVENT、NEW 分别为三个仓库外只读目录。ALT 是交易所文件的本地缓存。路径和密钥均不写入版本库。

```bash
export PYTHONPATH="$TOP:$TOP/../../src:$PWD/core/round49:$PWD/core/round50:$PWD/core/round51"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
A=core/round51
O=result/round51
V="$O/private"
mkdir -p "$V"
python "$A/study51.py"
python "$A/import51.py" --market-dir "$MARKET" --event-dir "$EVENT"
python "$A/import51.py" --new-dir "$NEW"
python "$A/daily51.py" --snapshot "$SNAP" --reference "$DAILY_REF"
python "$A/alt51.py" --base "$TOP/research/round49_additive_core_expansion/result/round49/private/base.parquet" --snapshot "$SNAP" --sources "$ALT" --out "$ALT"
python "$A/bridge51.py" --input-dir "$ALT"
for group in archive domestic alternative new
do
    python "$A/fit51.py" "$group"
    python "$A/book51.py" "$group"
    python "$A/replay51.py" "$group"
done
python "$A/costs51.py"
python "$A/flow52.py"
python "$A/context51.py" --snapshot "$SNAP"
for group in costs flow context
do
    python "$A/supplement51.py" "$group"
    python "$A/book51.py" "$group"
    python "$A/replay51.py" "$group"
done
python "$A/lock51.py"
python "$A/attribution51.py"
```

首次采集公开原件时，`alt51.py` 可额外指定 `--download`。复核已有发行版时应使用当时缓存。对于 domestic，本轮以 `--replay-recent` 复用四个与上一轮完全一致的预测文件族，其他各项重新训练。三组各 50 颗种子，三组各 30 条打散路径。十种子使用前十颗的日内均秩，同分按代码排序。

初始结果及证据须先提交，随后只提交 `development_lock.json`。校验通过后运行 `prepare51.py` 和 `validate51.py`，已完成的检验不能再次开启，异常中断可通过 `--resume` 复用签名相同的路径。后续历史比较按 `additive51.py`、`pressure51.py`、`distribution51.py`、`compare51.py lock` 顺序冻结候选，单独提交 `additive/lock.json` 后执行 `compare51.py history` 和 `proof51.py`，再生成报告。该比较只读取截至 2025 年末的历史区间。

完整测试采用 `PYTHONPATH=".:src:core/round49:core/round50:core/round51:$TOP/../../src" python -m pytest -p no:cacheprovider -q`。

[版本对照](../../result/round51/version_map.json)列出本地封存提交及 GitHub 对应提交。两处的提交元数据不同，文件树标识逐项相同。原始回执内保留本地封存提交标识。
