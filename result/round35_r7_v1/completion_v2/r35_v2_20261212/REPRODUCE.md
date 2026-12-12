# 实跑与断点恢复

在策略分支原服务器检出目录 `research/round35_r7_v1_regime` 执行。CoAlpha 使用 `CoAlpha/.local/public-factor-v2` 的 `因子_v2` 分支，授权凭据从原 `CoAlpha/.env.local` 读取，数据、原生账本与完整 API 回执保留在服务器。

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEEPSEEK_CONCURRENCY=1
python scripts/run_round35_completion.py --campaign r35_v2_20261212 --workers 16
```

当前第 1 批的检查点已保存。恢复前需要同一文本模型的可用授权 HTTPS 接口。若继续使用原网关，需要用服务端记录先核对未确认请求的结果及计费，再处理私有账本中对应的未确认请求。已有响应自动复用，未确认的旧请求由账本保护。使用另一个授权 HTTPS 端点时要使用该端点的授权密钥，现有未确认账目应保留供对账。

下面的子阶段可分别重跑各类审计。成功写出的旧先导回放、风险账户和确认缓存按指纹核对复用。`--partial` 从未收齐的开发提案生成诊断，不冻结候选。只有完整发现批才进入正式冻结。

```bash
python scripts/run_round35_completion.py --stage prepare
python scripts/run_round35_completion.py --stage legacy
python scripts/run_round35_completion.py --stage reference
python scripts/run_round35_completion.py --stage controls
python scripts/run_round35_completion.py --stage develop --batch 1 --partial
python scripts/run_round35_completion.py --stage alternatives
python scripts/run_round35_completion.py --stage ten
python scripts/run_round35_completion.py --stage benchmark --workers 1
python scripts/run_round35_completion.py --stage figures
python scripts/run_round35_completion.py --stage report
python scripts/run_round35_completion.py --stage export
```

原 Round35 的旧生成结果作为历史只读档案。旧协议复现使用原始修订与对应框架版本，补齐研究使用本页统一入口。预注册、输入快照、执行费用、账户窗口和源码修订参见 [交付清单](delivery_manifest.json)。
