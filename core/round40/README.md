# Round 40 复算说明

[研究报告](../../result/round40/ROUND40_RESEARCH_REPORT.md) · [裁决](../../result/round40/FINAL_DECISION.md) · [八组摘要](../../result/round40/candidate_summary.csv)

## 起点与约束

从 `round33_r7_v1` 的 `44a9c3b` 取干净的 Round 7 代码和归档。编号顺延至 Round 40。Round 39 发布分支缺少这套原始账户。首个提交 `85ebda7` 已锁定基准、数据指纹、三组实验、费用、切片、统计规则和八行试验登记。

原项目入口为 `scripts/run_round7.py`。本分支继承了该入口使用的 `core/round7/` 和 `result/round7/`，无需重训或运行会写回原目录的入口。程序从冻结的双头预测重新融合与风控，对每一笔基准成交和每一天的净值做精确比较。执行器使用预注册的 Stock 原生版本，注册清单同时绑定项目内的调用层和服务器的实际执行器文件。行情为只读 Hermes 快照。使用本机已有 ZyQuant 2.0.10 和原生依赖。

外部目录只能通过 `--external-factor-dir` 指定，必须位于工作树外。其下 `structure/` 与 `risk/` 各有只读的 `manifest.json`，内容为只含 `factor_id` 和 `sha256` 的对象数组。文件名为完整 ID 加 `.parquet`，列顺序为 `date, instrument_id, value`。只读取登记的三个值文件，核对文件、清单、类型、日期和唯一键，按信号日与标的精确连接。原始值、逐笔订单、净值与成交明细均不进入版本库。

## 从仓库根目录运行

需具备登记的原始面板、市场上下文、快照及只读交付。预注册已经完成，重放时不要重新登记。以下命令使用同一份清单。设置 shell 变量 `EXTERNAL_FACTOR_DIR` 指向外部交付根目录。

```bash
set -e
umask 077
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m core.round40.run --external-factor-dir "$EXTERNAL_FACTOR_DIR" --jobs 8
python -m core.round40.stats
python -m core.round40.checks
python -m core.round40.fixed_lots
python -m core.round40.summary
```

| 模块 | 任务 |
|---|---|
| contract | 校验登记表、冻结文件、原始账户指标和文件指纹 |
| external | 只读导入及开发期相关、残差、尾部诊断 |
| strategies、target | 双头融合复核、P1 可交易位置重排、P2 第二名干预、B 独立排名 |
| accounts、run | 原生执行、基准逐值比对、压力及控制实验 |
| stats | 资金组合、交易日对齐、区间统计、配对重采样、DSR 和判定 |
| checks、fixed_lots | 逐笔权重与成交核验、整手锁定的分袖现金可行性 |
| summary | 汇总八组主指标，绑定输出文件哈希，生成裁决 JSON |

## 全量测试

历史轮次的测试依赖分支 `src/` 内的扩展接口。若服务器优先导入共享版本，旧测试会找不到 `required_features`、`allow_terminal_open` 等参数。单独在测试进程预加载仓库自带包，再运行无筛选的 pytest。该设置不用于真实回测。控制文件与汇总测试使用本分支内的存档证据。

```bash
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p result/round40/private
PYTHONPATH="$PWD/src:$PWD" python -c 'import first_board_hermes,pytest,sys; print(first_board_hermes.__file__); sys.exit(pytest.main(sys.argv[1:]))' -p no:cacheprovider --basetemp=result/round40/private/test-tmp -q --tb=short
ruff check --no-cache core/round40
ruff format --no-cache --check core/round40
```

本次全量运行 98 项通过，包含原 Round 7、其他历史轮次以及本轮测试。Ruff 静态检查和格式检查均通过。提交前检查新增路径、文件类型与文本，历史文件保持原样。原始结果与两组控制的明细只在本地 `result/round40/private/`，报告和回执只保存汇总与指纹。
