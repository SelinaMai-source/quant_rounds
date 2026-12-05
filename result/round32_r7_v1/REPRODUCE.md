# Round32 服务器复现

在本课题 `research/` 中的分支 `round32_r7_v1` worktree 运行以下命令。原生账本从分支固定版本的 `first_board_hermes` 执行，需要可读的 Round30/Round31 私有账本与 R7 预测范围、Hermes 日线快照，以及服务器已有的 Hermes HTTP 和 AmazingData 授权。ZyQuant 已核对为 2.0.10。

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
python scripts/run_round32_r7_v1.py --stage all --workers 12 --resume
```

`--stage prepare` 核验源版本并冻结注册，`--stage baseline` 只做 R7 S0 parity，`--stage data` 做数据及 PIT 检查，`--stage fit --factor P3` 可单独训练已物化的指定因子，`--stage backtest` 完成正式账户。运行写入课题的 `result/round32_r7_v1/`，原始源与完整交易账本留在服务器。分支存档的数据和账本清单分别记录本课题相对路径、行数或 SHA256。基准旧账本逐项比对，无需改写原目录。

真实阶段、滚动成熟日、四种费用和两个风险阈值见 [预注册](audit/preregistration.json)。[正式报告](ROUND32_R7_V1_REPORT.md)
