# Round29 复现

依赖服务器的原 Round28 档案及 Round28.1 的纯诊断价格段，复用已有 ZyQuant 2.0.10、XGBoost 3.3.0、arch 和研究数据。

```bash
cd '/home/mxy/Stock/课题/一进二策略/research/round29_publish'
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python scripts/run_round29.py --resume --workers 14
```

使用 `--through data|features|train|backtest|analysis|report` 可分段运行。加 `--publish` 可正常提交并推送 Round29。账户及模型在服务器 `result/round29/`。
