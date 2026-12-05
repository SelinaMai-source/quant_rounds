# 更正后的 Round30 · 服务器复现

从 round30_r7_v1 课题工作树运行，工作树位于课题根目录的 research 下。本机保留原 R7 模型、已校验的 Hermes 与 AmazingData 档案及前轮研究缓存。脚本使用工作树内版本化原生引擎和 XGBoost 训练入口。

    cd /home/mxy/Stock/课题/一进二策略/research/round30_r7_v1_publish
    env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONPATH=src python scripts/run_round30_r7_v1.py --resume --workers 16
    env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONPATH=src python -c 'from first_board_hermes import baseline, fixed_sleeve_backtest; import pytest; raise SystemExit(pytest.main(["-q","-p","no:cacheprovider","tests/test_round30_r7_v1.py","tests/test_round28.py","tests/test_round28_1.py","tests/test_round29.py","tests/test_round30.py"]))'

可用 through 参数依次止于 gates、data、train、backtest、analysis 或 report。原件与已完成账户经哈希核验后可继续使用。产物在 /home/mxy/Stock/课题/一进二策略/result/round30_r7_v1。已有原始归档及认证信息应留在服务器。

- [基准和参数](../../result/round30_r7_v1/baseline_identity.json)
- [预注册](../../result/round30_r7_v1/audit/preregistration.json)
- [模型复用、重训与预测](../../result/round30_r7_v1/audit/model_reuse_and_training.csv)
- [账本清单](../../result/round30_r7_v1/audit/private_ledger_manifest.csv)
- [主报告](../../result/round30_r7_v1/ROUND30_R7_V1_REPORT.md)
