"""Summarize only the corrected R7 accounts and their causal-clock diagnostics."""
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from core.round27.io import write_json, write_text
from core.round28.report import md, percent, headline, operating
from core.stock_readonly import sha256_file

from .baseline import read
from .contract import BASELINE_STRATEGY_ID, COSTS, E0, ECONOMIC, MATRIX, NOISES, REPO, S0, STAGES

PREFERRED = ("2018-2023","2024-2025","2026-01_to_06","2026-07_to_11")


def p(v):
    return percent(v,True)


def point(v):
    return f"{float(v)*100:+.2f} pp" if pd.notna(v) else "—"


def loss_channels(root):
    f=pd.read_csv(root/"diagnostics/r7_funnel_fixed.csv",low_memory=False)
    base=f.loc[f["experiment"].eq(E0)&f["rank"].eq(0)&f["granularity"].eq("fixed_segment")]
    parts=[]
    for name in PREFERRED:
        lines=base.loc[base["period"].eq(name)].set_index("layer")
        raw,scored,gap,top,risk,plan,fill,closed=(lines.loc[x] for x in (
            "01_RAW_CANDIDATES","02_BOTH_HEADS_SCORED","03_GAP_ELIGIBLE","04_TOP2_PRE_RISK","05_ACTIVE_CLEAN_RISK",
            "06_PLANNED","07_FILLED","08_REALIZED"))
        label="ten_net_equal_day_mean"
        parts.append({"period":name,"raw_candidates_per_candidate_day":raw.rows/raw.days,
                      "common_rate":scored.rows/raw.rows,"gap_rate":gap.rows/scored.rows,"gap_net":gap[label],
                      "rank_uplift":top[label]-gap[label],"risk_selection_increment":risk[label]-top[label],
                      "risk_active_rate":risk.rows/top.rows,"filled_rate":fill.rows/plan.rows,
                      "fill_selection_increment":fill[label]-risk[label],
                      "pre_entry_raw":closed.before_entry_raw_equal_day_mean,
                      "post_entry_raw":closed.after_entry_raw_equal_day_mean,
                      "actual_net":closed.realized_net_equal_day_mean,
                      "post_entry_execution_delta":closed.realized_net_equal_day_mean-closed[label]})
    table=pd.DataFrame(parts).set_index("period")
    table.to_csv(root/"diagnostics/e0_decline_channels.csv")
    delta=table.loc[PREFERRED[-1]]-table.loc[PREFERRED[1]]
    roles={"gap_net":"gap 合格候选在买入后的机会",
           "rank_uplift":"融合后的 Top2 排名提升",
           "risk_selection_increment":"clean_risk 激活日的样本构成",
           "fill_selection_increment":"由风险激活到实际成交的样本构成",
           "post_entry_execution_delta":"真实成交退出与候选标签之间的差额"}
    weakest=min(roles,key=lambda f:delta[f])
    lines=[md(["分段","原候选/日","两头可评分","gap合格","合格池净标签","Top2排名增量","风险激活名额","风险选择增量",
               "实际成交/计划","成交选择增量","成交股买入前","买入后价格变化","实际平仓等日权净收益"],
              [[name,f"{r.raw_candidates_per_candidate_day:.1f}",percent(r.common_rate),percent(r.gap_rate),p(r.gap_net),
                point(r.rank_uplift),percent(r.risk_active_rate),point(r.risk_selection_increment),percent(r.filled_rate),
                point(r.fill_selection_increment),p(r.pre_entry_raw),p(r.post_entry_raw),p(r.actual_net)]
               for name,r in table.iterrows()]),"",
           f"相对 2024–2025，2026 年 7–11 月下降最大的可比描述指标是 **{roles[weakest]}**，变化 {point(delta[weakest])}。"
           f"同时，风险激活名额率变化 {point(delta['risk_active_rate'])}，成交/计划变化 {point(delta['filled_rate'])}，"
           f"已平仓等日权净收益变化 {point(delta['actual_net'])}。这些是不同截面和资金路径上的观察，现有数据无法单独识别市场结构变化、排名迁移和风险选择之间的因果关系。","",
           "成交前是 D 日收盘到 D+1 开盘，买入后按阶段内原实际退出日分开统计。成交前涨幅不计入策略收益。候选标签和实盘可交易净值采用各自的样本和分母。日内同一开盘报价既用于信号又用于模拟成交，这一限制仍影响可执行性解释。","",
           "[逐级样本与标签、Top1/Top2 胜率及尾部](diagnostics/r7_funnel_fixed.csv) · [E0 分段对照](diagnostics/e0_decline_channels.csv) · [Top1/Top2 实际平仓或末期持仓](diagnostics/r7_realized_and_terminal_by_rank.csv)",""]
    return lines


def private_manifest(root):
    paths=set((root/"data").glob("*.parquet"))
    for zone in ("private/strategies","private/common_lot_deltas","private/scopes"):
        paths.update((root/zone).rglob("*.parquet"))
    paths.update((root/"private").glob("*.parquet"))
    paths.update((root/"factors").glob("*.parquet"))
    pd.DataFrame([{"server_relative_path":str(f.relative_to(root)),"rows":pq.ParquetFile(f).metadata.num_rows,
                   "bytes":f.stat().st_size,"sha256":sha256_file(f)} for f in sorted(paths)]).to_csv(
                   root/"audit/private_derived_manifest.csv",index=False)



def boundary_effect(root):
    stage="stage2_2026_0101_1130"
    legacy=root.parents[1]/"result/round27/2026-01-01_2026-11-30/strategies"/BASELINE_STRATEGY_ID
    current=root/stage/"books"/S0/E0
    old,new=(pd.read_parquet(p/"nav.parquet").set_index("trade_date")["total_asset"] for p in (legacy,current))
    drift=new-old
    changed=drift.loc[drift.abs().gt(1e-8)]
    a=pd.read_parquet(legacy/"positions.parquet")
    a=a.loc[a["trade_date"].eq(old.index[-1])]
    b=pd.read_parquet(current/"terminal.parquet")
    keys=["signal_date","instrument_id"]
    added=b.merge(a[keys],on=keys,how="left",indicator=True,validate="one_to_one")
    added=added.loc[added["_merge"].eq("left_only")]
    net=float(added["unrealized_pnl"].sum())
    if len(changed)!=1 or abs(float(drift.iloc[-1])-net)>1e-6:
        raise AssertionError("Prior extension terminal-only explanation failed")
    effect={"earlier_daily_max_abs_cny":float(drift.iloc[:-1].abs().max()),"different_valuation_days":len(changed),
            "last_date":str(drift.index[-1].date()),"additional_terminal_positions":len(added),
            "additional_terminal_unrealized_pnl_cny":net,"phase_end_delta_cny":float(drift.iloc[-1]),
            "reconciliation_error_cny":float(drift.iloc[-1])-net}
    write_json(root/"audit/round27_terminal_decomposition.json",effect)
    return effect


def render(root,identity,verdict):
    from .diagnostics import closed_and_terminal_by_rank
    closed_and_terminal_by_rank(root)
    fit=read(root/"audit/training.json")
    data=read(root/"audit/data_sources.json")
    account=read(root/"audit/accounts.json")
    parity=read(root/"audit/original_window_parity.json")
    extension=read(root/"audit/round27_to_corrected_comparison.json")
    boundary=boundary_effect(root)
    tests=read(root/"audit/tests.json")
    spec=read(root/"audit/preregistration.json")
    counter=read(root/"audit/clean_risk_counterfactual.json")
    approved=[r["experiment_id"] for r in verdict if r["status"]=="CANDIDATE_FOR_FORWARD_VALIDATION"]
    local=[r["experiment_id"] for r in verdict if r["status"]=="LOCAL_OR_UNCERTAIN"]
    both_up=[r["experiment_id"] for r in verdict if min(r["historical_relative_wealth"],r["extension_relative_wealth"])>0]
    no=[r["experiment_id"] for r in verdict if r["status"]=="NOT_SUPPORTED"]
    notes=["# 更正后的 Round30 · 原生 R7 v1", "",
           f"**R7 原件 Gate A、原窗口 Gate B、Round27 原快照 Gate C 均通过。** 比较基准为 {BASELINE_STRATEGY_ID}，正式账户为 {E0}。",
           "",
           "先前 Round30 验证的是历史 fs00263 Top1 线的 R1_00_baseline。此次采用 R7 的 Five14/Ten13、90/10 融合、原 clean_risk 与 Top2 30%/10% 账户。Round28/29 的正式账户来自 v5 相关链。历史账本和数值保留原身份。",
           "",
           f"34 个配置、{account['main_accounts']} 个主账户已完成，其中正式等价引用 {account['equivalent_references']} 个。"
           f"核验 {fit['model_references']} 个年度×头×种子模型引用，原 R7 模型 90 个、旧轮次增列模型 630 个、重训 {fit['modes']['TRAINED']} 个。"
           "原 R7 的 2026 年度模型共 10 个，仅追加推断扩展窗口。所有原五种子的排名一致，原始分数只有一条有效种子路径。",
           "",
           "双阶段 S0 相对财富均为正：" + ("、".join(both_up) if both_up else "无") + "。",
           "进入后续未使用数据验证名单：" + ("、".join(approved) if approved else "无") + "。",
           "局部改善或证据不足：" + ("、".join(local) if local else "无") + "。",
           f"本轮不支持 {len(no)} 个配置。逐个结论及成本、统计、交易明细见后文。", "",
           "## R7 收益衰减出现在什么环节", "",*loss_channels(root),
           "## 原始合同、数据和复现", "",
           "Five 原 14 列使用 label_e2_net / next2_date，五档相关性，ndcg@1。Ten 仅去掉 g0_amount_log，使用 label_exit_rule_net / actual_exit_date，十档相关性，ndcg@2。两头均为 100 棵深度 2 的树、学习率 0.05、行列采样 1.0/1.0、rank:ndcg，以 17/42/73/101/202 五个种子分别执行年度训练。2026 只用 2023–2025 且标签须在 2026 年开始前成熟。",
           "",
           "先做头内百分位集成，使用共享键过滤 D+1 open / D+1 pre_close − 1 ≥ −1%，再于合格池内重排百分位，Ten/Five 按 90/10 融合。"
           "完整母样本提供 auction/style 历史状态。每个候选按各自 Top2 的 0.75/0.25 权重聚合风格分数，共用冻结阈值 0.32333333333333336 和 0.5993333333333334。"
           "每阶段 ¥300,000 独立空仓，Top2 的目标按全账户开盘前 NAV 的 30%/10% 乘以 clean_risk，本袖套现金及百股整手约束沿用 native 引擎。原 close_from_d2 及交易限制延迟退出继续适用。",
           "",
           f"原最终 head ensemble 及信号截止 {parity['signal_end']}。原候选和原种子预测到 {parity['seed_end']}，原账户退出行情到 {parity['market_end']}。"
           f"原窗口复现 {parity['trades']:,} 笔平仓、¥{parity['final_asset']:,.2f} 期末 NAV，MaxDD {percent(parity['max_drawdown'])}。"
           f"逐日和逐笔金额核对容差 ¥{parity['money_atol']:.0e}，排名、键和风险输出严格一致。",
           "",
           f"Round27 原快照回放期末 ¥{extension['old_asset']:,.2f}。此次 E0 同期 ¥{extension['new_asset']:,.2f}，差 ¥{extension['delta_cny']:+,.2f}。"
           f"用开盘可得状态替代标签来源状态的独立核对发现 {data['opening_blocker_differences_all_years']} 个候选口径差异，扩展 gap 浮点值及缺失掩码变化 {data['release_gap_differences']} 个。"
           f"正式期两套账户的已平仓交易身份和每日风险倍率一致。净值只在 {boundary['last_date']} 发生差异，"
           f"来自本次保留 D+1 在窗口内的买入，新增 {boundary['additional_terminal_positions']} 笔末日持仓并按收盘价估值，"
           f"未实现净额 ¥{boundary['additional_terminal_unrealized_pnl_cny']:+,.2f}，与净值差一致。[阶段末专项对账](audit/round27_terminal_decomposition.json)",
           "",
           f"新增候选从 2026-07-02 起共 {data['extension_candidates']:,} 个，六月桥接的 {data['bridge_candidates']} 个候选证据通过原分区哈希复用。"
           f"7 月 24 日的 R7 first/last 封单指标 {data['r7_july24_first_last_seal']['nonmissing']}/{data['r7_july24_first_last_seal']['rows']} 有值。"
           f"十因子备选池共 {data['factor_inputs']['key_rows']:,} 键，重算缺键 {data['factor_inputs']['keys_recomputed']}，本轮新增下载 {data['new_downloads']} 个文件。"
           f"N3 使用此前补查过的分钟档，仍有 {data['factor_inputs']['minute_cache_validation']['states'].get('DAILY_CLOSE_OR_OPEN_UNAVAILABLE_OR_MISMATCH',0)} 个股票日无法与日线核对，因子按冻结缺失定义保留。没有因此改变任一模型的原始训练或预测掩码。",
           "",
           f"预注册 SHA256 {spec['sha256']}。[基准身份](baseline_identity.json) · [原窗口账本](audit/original_window_parity.json) · [Round27 快照复现](audit/round27_snapshot_reproduction.json) · [新旧延伸账本差异](audit/round27_to_corrected_comparison.json) · [数据和单位](audit/data_sources.json) · [训练复用](audit/model_reuse_and_training.csv) · [预注册](audit/preregistration.json)",""]
    metrics={}
    for stage,dates in STAGES.items():
        path=root/stage
        frame=pd.read_csv(path/"summary.csv")
        metrics[stage]=frame.set_index("experiment")
        notes.extend([f"## {dates[0]} 至 {dates[1]}","",headline(frame),"",
                      "### 基准账户运营指标","",operating(frame.loc[frame["experiment"].eq(E0)]),"",
                      md(["买入笔数","期末持仓","回撤峰/谷/恢复日","佣金","过户费","印花税","滑点"],[
                        [r.buy_fills,r.terminal_positions," / ".join(str(v) if pd.notna(v) else "未恢复" for v in (r.dd_peak,r.dd_trough,r.dd_recovery)),
                         f"¥{r.commission:,.2f}",f"¥{r.transfer_fee:,.2f}",f"¥{r.stamp_tax:,.2f}",f"¥{r.slippage_cost:,.2f}"]
                        for r in frame.loc[frame["experiment"].eq(E0)].itertuples()]),"",
                      f"[完整四费用指标与差额]({stage}/cost_scenarios.csv) · [分年]({stage}/yearly_returns.csv) · [分月]({stage}/monthly_returns.csv) · [净值图]({stage}/nav.png) · [回撤图]({stage}/drawdown.png) · [逐日净值]({stage}/daily_nav.csv) · [拒单分类]({stage}/rejection_reasons.csv) · [实际费用]({stage}/realized_fee_verification.csv) · [Top2 与风险归因]({stage}/trade_attribution.csv) · [期末财富对账]({stage}/lot_attribution.csv) · [月份与交易集中度]({stage}/concentration.csv)",""])
    notes.extend(["## 30 个增量检验和三组噪声","",
                  "Δ累计以百分点计，期末相对财富按候选 NAV / 同收费同阶段 E0 NAV − 1。CAGR 为实际估值日历天数年化，Sharpe 为按日配对收益、样本标准差和 √252。"
                  "所有增量候选合并为 30 个检验，分别对两阶段做 20 日循环区块 Bootstrap（同索引 5,000 次）、单侧 Holm 和 Hansen SPA。"
                  "经济门与统计判定独立。历史经济门包含剔除 2024/2025 的月份后相对对数财富为正，2026 此项为不适用。",
                  "","2026 数据已被多轮查看。这次更正仍是一项历史重新检验。",""])
    bstats={s:pd.read_csv(root/s/"paired_bootstrap.csv").set_index("experiment") for s in STAGES}
    def cell(code,stage):
        r=metrics[stage].loc[code]
        c=bstats[stage].loc[code]
        return f"{r.delta_sharpe:+.3f} / {point(r.delta_total_return)} / [{c.delta_sharpe_p025:+.3f}, {c.delta_sharpe_p975:+.3f}] / {c.holm_p_one_sided:.3f}"
    notes.extend([md(["配置","历史 ΔSharpe / Δ累计 / ΔSharpe 95%区间 / Holm p","延伸期 ΔSharpe / Δ累计 / ΔSharpe 95%区间 / Holm p","判定"],
                     [[r["experiment_id"],*[cell(r["experiment_id"],s) for s in STAGES],r["status"]] for r in verdict]),""])
    for s in STAGES:
        spa=read(root/s/"spa.json")["p_values"]
        noise=read(root/s/"noise_paired_bootstrap.json")
        notes.extend([f"{s} 的 30 候选 SPA lower / consistent / upper p 值为 "+"/".join(f"{spa[k]:.4f}" for k in ("lower","consistent","upper"))+
                      f"。[收益差和 Sharpe 区间]({s}/paired_bootstrap.csv) · [固定经济门]({s}/economic_gate.csv)","",
                    md(["噪声位置","ΔSharpe","Δ累计","ΔSharpe 95%区间"],
                       [[r["experiment"],f"{r['observed_delta_sharpe']:+.3f}",point(r["observed_delta_return"]),
                          f"[{r['delta_sharpe_95'][0]:+.3f}, {r['delta_sharpe_95'][1]:+.3f}]"] for r in noise]),""])
    notes.extend(["1.0/1.0 行列采样下，噪声衡量新增一个可选分裂变量改变选股和资金路径的幅度。三个接入位置共用同一列，均排除于经济检验家族。",
                  "",
                  f"候选排名搭配 E0 风险倍率的诊断状态为 {counter['status']}，实际额外账户 {counter['books']} 套。"
                  + ("[风险反事实账户](diagnostics/clean_risk_counterfactual.csv)" if counter["books"] else ""),
                  "",
                  "[头级原始/共同样本/条件 IC](factors/factor_evidence_stage.csv) · [各月因子缺失与分布](factors/factor_evidence_month.csv) · [模型覆盖](factors/model_sample_coverage.csv) · [计划成交覆盖](factors/order_coverage.csv) · [相关性](factors/redundancy.csv) · [固定方向分位和并列尾部](factors/tie_aware_quantiles_stage.csv)",
                  "",
                  "S0 的精简逐年交易、计划、风险和拒单 CSV 位于两阶段目录。原始数据和完整账本留在服务器。[私有账本哈希](audit/private_ledger_manifest.csv) · [私有派生产物哈希](audit/private_derived_manifest.csv) · [复现命令](REPRODUCE.md)",""])
    write_text(root/"ROUND30_R7_V1_REPORT.md","\n".join(notes))
    write_text(root/"REPRODUCE.md",(REPO/"configs/round30_r7_v1/REPRODUCE.md").read_text().replace("../../result/round30_r7_v1/","./"))
    private_manifest(root)
    write_json(root/"audit/release.json",{"status":"COMPLETE","main_accounts":account["main_accounts"],"model_references":fit["model_references"],
               "research_baseline":BASELINE_STRATEGY_ID,"approved":approved,"local":local,"unsupported":len(no),
               "tests":tests["status"],"preregistration":spec["sha256"],"report_sha256":sha256_file(root/"ROUND30_R7_V1_REPORT.md")})
