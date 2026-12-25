# Round 49 · 三因子底座的前向增量

[开发契约](../../result/round49/protocol.json) · [数据范围](../../result/round49/input_audit.json) · [逐折训练](../../result/round49/folds.json) · [相关性](../../result/round49/correlations.csv)

## 研究对象

沿用 U1 事件池、当日收盘排序、次日开盘尝试买入前三名的冻结账户。两笔独立资金轮转，每次合计目标为净值的 40%，每个标的等分。每笔滑点 12.3 bp，佣金 2 bp 和过户费 0.1 bp 合计最低 5 元，卖出印花税 5 bp。原生执行器负责手数、停牌、限价和延迟退出。BASE_A 采用 P1，BASE_B 采用 P2。BASE_AB 用两套参数分别重训，分别与同参数的三因子父组合配对。

只在 2018–2023 研究增量。年度模型回看三个完整自然年，按元旦前已实际退出并有净收益的样本训练。2015–2017 仅预热。新增列按阶段追加，不重排原有列。每次训练用十档日内相关度标签、NDCG 前三、节点列抽样 0.8、其他行列抽样 1。每组 50 个模型先按日排序再平均，每组复用 30 个同分打散序列。每个子方案与父方案的组号、序列号相同。

## 数据与重建

脚本依赖有授权的 U1 冻结事件池、历史行情和 Stock 执行器。设置 `TOP` 为课题根目录，使用研究环境 XGBoost 3.4.1。原始池位于 `research/U1_top3_20261222`，历史参数、成本模块与开发期参考排名前缀位于 `research/pair_routes_2025`。外部输入目录仅交接只读三列文件 F20、b940d799 及各自 JSON 摘要。运行于仓库根目录的独立工作树，原始数据与大体积账本不入库。

```bash
export PYTHONPATH="$TOP:$TOP/../../src" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
A=core/round49
O=result/round49
V="$O/private"
mkdir -p "$V"
E="$TOP/research/forward_inputs_20261225"
D="$V/derived"
python "$A/features.py" --pool "$TOP/research/U1_top3_20261222/pool_to2025.parquet" \
  --snapshot "$TOP/../../data/datasets/hermes-cn-a-2010-20260724-v7-all-features" \
  --micro "$TOP/../../data/source_snapshots" --out "$D"
python "$A/prepare.py" --external-factor-dir "$E"
python "$A/screen.py" --features "$D" --external-factor-dir "$E"
for stage in base stage1
do
  python "$A/train.py" "$stage" 32
  python "$A/accounts.py" "$stage" 20
done
python "$A/admission.py" stage1
python "$A/train.py" stage2 32
python "$A/accounts.py" stage2 20
python "$A/admission.py" seal
python "$A/verify.py"
python -m pytest -q -p no:cacheprovider "$A"
```

`prepare.py` 把行情、输入值和成熟标签按日期下推过滤，封存二进制摘要。`train.py` 对每个父组合只映射历史排名矩阵的相同开发期前缀，精确比对三组预测。`native.py` 沿用原研究的进程内成本适配和日程加速。`accounts.py` 核对原生逐笔账本，并将两个父组合每组首个同分账户的净值与历史前缀比较到倒数第二天。末日原长区间允许开立跨年新仓，开发期账户按自身末端拒绝无法完成的信号。

## 选择与复核

日截面共同有效证券不少于 3 只，先取同日秩相关，再求日均值和绝对值。相关表另列逐日取绝对值后再平均的敏感性结果。判定用未舍入值。相对同一底座，年化、Sharpe、删去最佳三年后的年化须同时提高，回撤最多恶化 1 个百分点，且至少 85 个账户通过。入围的资金流列须有可核查的可见时间。开盘价已经形成再按同价买入只作信息诊断。没有可晋级的四因子方案时，五因子清单保持为空。

`verify.py` 按交易日重建所有账户指标。将同组同序列的每日对数收益差在 90 个账户间取均值，再对共同交易日做长度 20 的循环分块抽样，抽样 5,000 次。给出每日期望对数增量的区间和单侧中心化自助检验，按所有配对进行 Holm 校正。它衡量历史不确定性，不改变预设晋级条件。

`paired.py` 使用已保存的三组日排名，按原同分序列计算父子组合在可执行信号日的 Top3 名单重合度和逐账户指标变化。它不改变模型或名单。复核配对诊断时在开发封存完成后执行下列命令。

```bash
python core/round49/paired.py
```
