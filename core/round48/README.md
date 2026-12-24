# 开发期复核

结果文件位于 [result/round48](../../result/round48/)。完整公开文件可在仓库根目录离线校验。

~~~sh
sha256sum -c result/round48/SHA256SUMS
PYTHONPATH=.:src python -m pytest -q core/round48
~~~

## 数据边界

[extract.py](extract.py) 在查询源表时下推日期谓词，将原始掩码、原始预测、成熟收益、风险输入和市场行情分别保存至独立的开发区。行情截止 2023 年 12 月 29 日，信号最晚为前一日。原始历史上下文仅用于热身，2015–2017 年用于首个三年训练窗口。每个训练年份只用当年元旦以前成熟的标签。原始市场快照可能包含后续修订，日期裁剪无法证明历史版本均与当时发布内容一致。

外部输入只接受只读目录，清单名称为 manifest.json。每列文件必须恰好包含 date、instrument_id、value，文件权限为 0444。程序先检查每个行组的日期上界，再核对哈希、键、记录和有效值数量。全期文件不能作为开发输入。

## 复核程序

| 文件 | 职责 |
|---|---|
| [contract.py](contract.py) | 固定筛选口径、名额、方向和种子 |
| [features.py](features.py) | 以本地日线及可见分钟线计算六项收盘特征 |
| [screen.py](screen.py) | 检查相关、残差和原混合排名第 2 与第 3 名的相对结果 |
| [account.py](account.py) | 核对原始预测，五种子训练，运行连续、独立年度及置换账户 |
| [diagnostic.py](diagnostic.py)、[cash.py](cash.py) | 做成对检验，按信号日及仓位名次区分相同股票、换股和单边成交 |
| [prior.py](prior.py) | 从已有账户的日记录中截取相同开发区间 |
| [audit.py](audit.py)、[report.py](report.py) | 核验锁定结果，生成对应本轮空名单的报告 |

原生复算需要兼容的本地研究环境及未公开的行情、历史预测、归档账户。按已有项目布局将独立工作树放在 research 目录，使用预注册提交 1052ada 创建新的实验工作区。正式发布版本已锁定，程序拒绝覆盖现有裁决。以下命令仅适用于拥有授权输入、尚未锁定的独立副本。

~~~sh
export PYTHONPATH=.:src
python -m core.round48.extract --external-factor-dir "$DEV_INPUT"
python -m core.round48.screen
python -m core.round48.account --workers 14
~~~

[原始投影摘要](../../result/round48/data_audit.json)记录本次开发切片的哈希。年度重置账户和连续账户起始资金相同。每个置换种子只在同日有效样本内重排新列，保持缺失掩码，所有训练和预测年份复用这一映射。排序、风险和费用均按原生路径计算。本轮没有多列组合入选，账户检验只涉及两个单列替换。未通过门槛的方案不运行后续账户。

## 全量测试

若服务器同时安装了旧版执行器，测试收集时先载入此分支的同名包，避免历史模块改变导入顺序。下列命令不修改引擎和测试。

~~~sh
PYTHONPATH=.:src python -B -c 'import first_board_hermes, pytest; raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider"]))'
~~~
