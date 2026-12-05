# Round31 服务器复现

在课题目录下的 research/round31_r7_v1_publish 工作树运行。原 R7 帐本和模型、现有 Hermes/AmazingData 源及本课题下载缓存必须可读。可先执行 through baseline 独立重放 E0 和无风险层账户。through fip 优先完成两阶段 FIP 与同方法 RET60 的 S0。

    cd /home/mxy/Stock/课题/一进二策略/research/round31_r7_v1_publish
    env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONPATH=src python scripts/run_round31_r7_v1.py --resume --workers 16

可通过 tests/test_round31_r7_v1.py 与原 R7 回归套件运行检查。实际账户与原始下载存放在课题 result/round31_r7_v1。GitHub 发布代码、数据哈希和精简结果。保留服务器现有的只读连接设置和数据权限。
