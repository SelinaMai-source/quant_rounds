# Round35 复现入口

在 Quant Round 的 `round35_r7_v1_regime` 检出中运行
`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/run_round35_r7_v1.py --stage all --workers 22 --resume`。

日期级因子代码来自 CoAlpha `因子_v2` 提交 `0faef9d3c381d89cf982e38fc2ac1d570cd1bd43`，在 CoAlpha 的 `.local/public-factor-v2` 独立检出使用。密钥从原私有配置读取。

原输入以 Round34 审计哈希校验。顺序为 `baseline`、`ablations`、`diagnostics`、`pairs`、`mine`、`evaluate`。
生成请求使用私有回执按原逻辑请求恢复。所有实际候选保存原生成记录，原生账本来自 Stock 执行器。
