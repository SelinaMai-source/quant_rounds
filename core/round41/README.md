# Round 41 复算

[研究报告](../../result/round41/ROUND41_RESEARCH_REPORT.md) · [裁决](../../result/round41/FINAL_DECISION.md) · [数据覆盖](../../result/round41/availability.csv)

本分支从 Round 40 的 `710ce7c` 派生。基准原始源文件和历史结果保留原状。开发期分析和候选登记在 `b9fd6d6`，开发期判定和验收清单在 `7f078a5`。后续步骤仅允许 R7 与 P2_SMOOTH，任何输入指纹不一致时停止。

## 开发期

在仓库根目录执行。依赖已登记的本机日线、分钟档案、行业归属、候选面板和 ZyQuant 2.0.10。部署时通过环境变量 `EXTERNAL_FACTOR_DIR` 指定仓库外只读交付目录，脚本仅通过命令行接收该目录。其 risk 子目录内包含哈希清单和两个已登记的三列值文件。交付按日期过滤后使用，只做全文件完整性校验。输入文件、样本级中间值和交易明细保留在本机。

```bash
set -e
umask 077
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD"
mkdir -p result/round41/private
python -m core.round41.development --external-factor-dir "$EXTERNAL_FACTOR_DIR"
python -m core.round41.daily
python -m core.round41.auction
python -m core.round41.sector
python -m core.round41.native
python -m core.round41.forensics
python -m core.round41.experiment
python -m core.round41.stats
python -c 'from core.round41.gate import decide,read,OUT; assert decide()==read(OUT/"development_gate.json")'
```

开发期以分支自带的原生执行器支持期末持仓盯市，避免使用下一年的行情。用交易日和退出日双重限制已实现标签。候选只按预注册版本运行，不重新登记或覆盖验收授权。

## 已封存方案的验收

验收阶段使用与原 R7 相同的服务器执行器，其哈希绑定在前一轮登记中。将 `STOCK_SRC` 设为该服务器上的原始 Stock 源目录。只有完整环境和全部已登记数据在位时才能复算，仓库中只有汇总记录和校验值。

```bash
PYTHONPATH="$STOCK_SRC:$PWD" python -m core.round41.acceptance --external-factor-dir "$EXTERNAL_FACTOR_DIR"
python -m core.round41.acceptance_stats
python -m core.round41.attribution
```

验收先重建开发期订单，逐条检查前缀，再核对开发期每日净值与完整历史的对应部分。主账户复核 2,158 笔成交。订单分析按信号日归类，窗口内的交易胜率和成交统计按退出日归类。

## 测试

历史轮次使用分支自带的扩展接口。单独在测试进程预加载该包，无筛选运行全部测试。148 项通过，代码静态和格式检查通过。

```bash
PYTHONPATH="$PWD/src:$PWD" python -c 'import first_board_hermes, pytest, sys; sys.exit(pytest.main(sys.argv[1:]))' -q -p no:cacheprovider --basetemp=result/round41/private/test-tmp --tb=short
ruff check --no-cache core/round41
ruff format --no-cache --check core/round41
```
