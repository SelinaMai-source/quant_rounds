# Round33 服务器复现

从课题 `research/round33_r7_v1_publish/` 执行。Git 起点为 `b3b4a0db5a7712074c7ce0ed723c5b3b6a886af3`。需要课题内 Round30/31 私有原生账本、原 R7 的模型和预测、Round31 财报与 Round32 行情及解禁只读档案。首次复现缺失的元数据和公告样本使用服务器既有 Hermes HTTP 配置及公开原件下载。ZyQuant 2.0.10 读取固定快照。

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
python scripts/run_round33_r7_v1.py --stage all --workers 14 --resume
```

`--stage prepare` 冻结预注册，`--stage baseline` 独立重放两阶段 S0，`--stage data` 核验时点和构建因子，`--stage diagnostics` 运行五个新增诊断账户，`--stage backtest` 完成可运行原生账户与缓存验证。原数据、模型、完整账本保留服务器相对路径，发布文件包含哈希和精简账本。

[预注册](audit/preregistration.json) · [数据清单](audit/data_manifest.csv) · [正式报告](ROUND32_R7_V1_REPORT.md)
