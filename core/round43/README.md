# Round 43 · 集合竞价时点和独立低换手账户

[研究报告](../../result/round43/ROUND43_RESEARCH_REPORT.md) · [决策](../../result/round43/FINAL_DECISION.md) · [冻结契约](../../result/round43/frozen_manifest.json) · [开发锁](../../result/round43/development_lock.json)

## 输入与复核顺序

本轮仅使用只读日频三列面板和行情，未导入外部信号生成代码。历史账户使用冻结的 R7 90/10 融合与原费率。运行需有已授权行情快照、历史逐笔及同级工作树的原始私有资料。公开汇总文件不足以还原行情或成交。

| 模块 | 工作及边界 |
|---|---|
| [capture.py](capture.py) | 按原候选 T+1 日历获取分日快照和 000905.SH 日线，按主表变更记录补查历史代码，第三方日志与原始数据留在本地 |
| [registry.py](registry.py) | 在运行账户前固定设计、序号、成本、开发范围和 SHA-256 |
| [opening.py](opening.py) 与 [auction.py](auction.py) | 验证原开发档案，先决定可交易数据，再独立做事后分布归因；原生回放仅覆盖开发期 |
| [timestamps.py](timestamps.py) | 对两批快照重做首帧、同时间冲突、量额、开盘和前收核对。留出期只做可见时点和数据覆盖审计 |
| [sleeves.py](sleeves.py)、[buffer.py](buffer.py) 与 [hedge.py](hedge.py) | 开发期切片、股票执行与对冲流水，未入围不得作为独立账户验收 |
| [release.py](release.py) 与 [acceptance.py](acceptance.py) | 按开发锁复核账户名单和开发前缀，再计算净值、固定权重及现金对照 |
| [finalize.py](finalize.py) | 按成交额核对成本、各期起止净值、试验登记和最终裁决 |

保留同级 Round 40 工作树的 P2_HALF 原始 S0 订单、Round 41 的开发行情缓存和 Round 42 的 R7_REF 六种原生账本。R7_REF 按旧回执逐表验签并复核归档 S0。开发期终日仍有持仓，使用分支内支持截止日盯市的兼容执行器。不得用含未来退出的收益回填。

## 本机复跑

从分支根目录运行。需 Python 3.11+、pandas、numpy、scipy、pyarrow、zyquant、本机 Stock 快照和相同版本的读写环境。采集阶段另需 AmazingData 与 python-dotenv。仅用环境变量传入受保护的文件位置，禁止传入明文密码。AUCTION_ARCHIVE 指向开发期只读分日原档和 SHA 清单，EXTERNAL_FACTOR_DIR 指向外部只读 13 列交付的目录，每个文件只有 date、instrument_id、value。SECURITY_MASTER 指向含 md_security、md_sec_chg 的原始证券主表目录。

在隔离的复跑工作树使用以下顺序。已有原始数据和指数文件时可跳过采集。重新下载的上游修订或序列化差异可能触发哈希不符，不能静默更新登记。

```bash
set -eu
umask 077
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m core.round43.capture --credentials "$SDK_CONFIG_FILE" --security-master "$SECURITY_MASTER"
# 已有冻结契约时跳过首次登记
if [ ! -f result/round43/frozen_manifest.json ]; then
    python -m core.round43.registry --external-factor-dir "$EXTERNAL_FACTOR_DIR" --auction-archive "$AUCTION_ARCHIVE"
fi
python -m core.round43.opening --auction-archive "$AUCTION_ARCHIVE"
python -m core.round43.sleeves --external-factor-dir "$EXTERNAL_FACTOR_DIR"
python -m core.round43.release --external-factor-dir "$EXTERNAL_FACTOR_DIR"
python -m core.round43.timestamps
python -m core.round43.finalize
```

该分支的验收程序锁定这批输入和两个合格的独立账户，缺失或不符时停止。新一期研究需单独登记。

## 测试

```bash
mkdir -p result/round43/private
PYTHONPATH="$PWD/src:$PWD" python -B -c 'import first_board_hermes, pytest, sys; sys.exit(pytest.main(sys.argv[1:]))' -q -p no:cacheprovider --basetemp=result/round43/private/test-tmp --tb=short
ruff check --no-cache core/round43
ruff format --no-cache --check core/round43
```
