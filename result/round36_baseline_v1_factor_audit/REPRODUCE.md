# Round36 因子审计复跑

执行目录为本分支的服务器检出。运行结果写在课题下同名 result 目录。依赖 Round35 已验证原生档案，使用 CoAlpha 的历史检出作为只读导入，不涉及模型 API。

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/run_round36_factor_audit.py --stage legacy
python scripts/run_round36_factor_audit.py --stage native --workers 12
python scripts/run_round36_factor_audit.py --stage prediction --workers 8
python scripts/run_round36_factor_audit.py --stage report
```

原生逐日账本的服务器相对索引为阶段下 `books/费档/实验__风险口径`，E0 使用原别名 `R34_E0_R7V1`。按 [账本指纹](native_receipts.csv) 核对。个股原始行、模型及订单保存在服务器。 [结果表](Baseline_V1_Factor_Analysis.md)
