# Round28.1 复现

在服务器已连接的课题目录中使用既有 ZyQuant 及 Round28 可验证档案。私有账本存放在 `result/round28_1/<阶段>/books/`。

```bash
cd '/home/mxy/Stock/课题/一进二策略/research/round28_1_publish'
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python scripts/run_round28_1.py --resume --workers 8
```

使用 `--through data|features|train|backtest|analysis|report` 可停在对应阶段。加 `--publish` 可正常提交并推送研究分支。原始文件、供应商数据和逐笔订单保留服务器。
