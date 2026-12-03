# Round30 复现

在服务器的 Round30 工作树执行。ZyQuant 2.0.10 与 XGBoost 3.3.0 为归档已验证环境。工作树的 src 提供原执行器。既有 Hermes 快照、Round27 数据和 Round28/29 因子缓存来自工作树上两级的课题目录。

    env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONPATH=src python scripts/run_round30.py --resume --through report --workers 14
    env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONPATH=src python -c 'from first_board_hermes import baseline, fixed_sleeve_backtest; import pytest; raise SystemExit(pytest.main(["-p", "no:cacheprovider", "tests/test_round30.py", "tests/test_round28.py", "tests/test_round28_1.py", "tests/test_round29.py"]))'

可把 through 参数设为 legacy、data、factors、train、backtest、analysis 或 report，用同一产物目录验证和继续。完整私有账本与数据位于 /home/mxy/Stock/课题/一进二策略/result/round30。用于缺口补查的本机 Hermes HTTP 配置和 AmazingData SDK 登录由服务器提供。

- [预注册与参数](../../result/round30/audit/preregistration.json)
- [源数据与时间边界](../../result/round30/audit/data_requirements.json)
- [模型哈希](../../result/round30/audit/models.csv)
- [主账户哈希](../../result/round30/audit/private_ledger_manifest.csv)
- [历史阶段净值](../../result/round30/stage1_2018_2025/daily_nav.csv)
- [延伸阶段净值](../../result/round30/stage2_2026_0101_1130/daily_nav.csv)
