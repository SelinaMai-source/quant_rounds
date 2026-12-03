# Round 28 复现

在课题目录内的 Round 28 Git worktree 运行。需要服务器原有 ZyQuant 2.0.10、XGBoost 3.3.0、pandas、PyArrow、scipy、matplotlib、pytest 和 arch。可使用项目现存的 arch 9.0.0 隔离环境。Round 27 已校验输入和 Hermes 原始公告归档由服务器路径提供。

```bash
cd '/home/mxy/Stock/课题/一进二策略/research/round28_publish'
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python scripts/run_round28.py --resume --workers 12
```

`--resume` 复用已核验的私有模型和各阶段结果。首轮可省略 `--resume`。加 `--publish` 通过发布名单写入本 worktree，提交并推送 Round 28 分支。服务器私有输出位于 `/home/mxy/Stock/课题/一进二策略/result/round28/`。数据指纹、来源及原始文件哈希见 `audit/`。复现需要访问被引用的归档及服务器的原研究依赖。

`--through data`、`--through train` 和 `--through accounts` 分别停在因子构造、训练或账户阶段。账户净值按日估值，训练阶段单位为股票和信号日。
