# Round 42 冻结账户与全市场增量检验

[研究报告](../../result/round42/ROUND42_RESEARCH_REPORT.md) · [决策](../../result/round42/FINAL_DECISION.md) · [预注册](../../result/round42/frozen_manifest.json) · [开发锁](../../result/round42/development_lock.json)

本目录只读取外部日频数值。外部目录必须位于工作树外，由当前用户持有并去掉写权限。清单和每个数据文件权限为 0444。清单提供匿名 ID、SHA-256、覆盖和尝试数。每个文件严格为 date、instrument_id、value 三列。禁止上传外部文件、原始市场快照和逐笔账本。

## 从已冻结证据复跑

在本分支根目录、独立的本机工作树运行。需要 Python 3.11+、pandas、numpy、pyarrow、scipy、scikit-learn、threadpoolctl、本机行情归档和冻结 Stock 执行器。开发模型没有入库。须保留两个旧工作树的只读 S0 控制账户及已登记的 R7 归档。单独克隆仓库不足以运行真实账户测试。

* 同级 round40_r7_v1_orthogonal 工作树的 result/round40/private/accounts/P2_HALF/S0
* 同级 round41_r7_v1_rank2_forensics 工作树的 result/round41/private/acceptance/P2_SMOOTH/S0

每个目录必须有 orders、trades、nav 三份 parquet，哈希与旧版回执匹配。设置 STOCK_SRC 指向冻结执行器的 src，EXTERNAL_FACTOR_DIR 指向只读交付。下列命令会在本轮目录生成本地账本并重算统计。

```bash
set -eu
umask 077
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$STOCK_SRC:$PWD"
python -m core.round42.run restore --external-factor-dir "$EXTERNAL_FACTOR_DIR"
python -m core.round42.run native --external-factor-dir "$EXTERNAL_FACTOR_DIR"
python -m core.round42.run sleeve --external-factor-dir "$EXTERNAL_FACTOR_DIR"
python -m core.round42.accept
```

[registry.py](registry.py) 在首次运行前登记规则，若已有登记或账本将拒绝重置。[run.py](run.py) 的 develop 阶段只开放截至 2023-12-28 的信号与截至 12-29 的到期结果。复跑使用 restore 在临时目录重建模型，逐字节核验模型与诊断，保留已发布的开发锁。模型与环境版本变化可能触发哈希失败。

| 实现 | 核验职责 |
|---|---|
| [external.py](external.py) | 验证只读权限、格式、哈希、日期和联合主键 |
| [signals.py](signals.py) | 第二名风险方向与 AUC、14 列相关性、时间块抽样和逐折校准 |
| [native.py](native.py) | 原生账户、历史账户复原、首位订单与时序对照 |
| [sleeve.py](sleeve.py) | 独立市场账户、公告时点、开盘执行、交割受限和费用 |
| [stats.py](stats.py) | 固定资本权重、成对区间、年度表与多重检验 |
| [accept.py](accept.py) | 比对登记、开发锁、实际账户集合、哈希与验收规则 |

## 测试

按历史项目约定，完整单元测试先导入分支自带兼容包。部分旧轮次测试依赖其中的 required_features 和 allow_terminal_open 参数。正式原生账户单独启动进程，运行前核对 Stock 执行器哈希。

```bash
export PYTHONDONTWRITEBYTECODE=1
mkdir -p result/round42/private
PYTHONPATH="$PWD/src:$PWD" python -c 'import first_board_hermes, pytest, sys; sys.exit(pytest.main(sys.argv[1:]))' -q -p no:cacheprovider --basetemp=result/round42/private/test-tmp --tb=short
ruff check --no-cache core/round42
ruff format --no-cache --check core/round42
```
