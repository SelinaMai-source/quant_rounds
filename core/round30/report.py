"""Render the decision from the verified Round30 accounts and diagnostics."""

import json

import pandas as pd

from core.round27.io import write_json, write_text
from core.round28.report import headline, md, operating, percent
from core.stock_readonly import sha256_file

from .contract import COSTS, DIRECTIONS, E0, ECONOMIC, EXPERIMENTS, FLAGS, NOISE, REPO, S0, STAGES

PHASES = ("2018-01-01 至 2025-12-31", "2026-01-01 至 2026-11-30")


def read(root, name):
    return json.loads((root/name).read_text())


def p(value):
    return percent(value, True)


def phase_result(root, stage, desc, summary):
    r = summary.loc[E0]
    period = "yearly" if stage.startswith("stage1") else "monthly"
    dates = pd.read_csv(root/stage/f"{period}_returns.csv").set_index("period")
    return [f"## {desc}", "", headline(summary.reset_index()), "", "### 基准账户细项 · S0", "",
            operating(summary.loc[[E0]].reset_index()), "",
            md(["初始估值日","末估值日","交易日","实际买入","市场门拒绝","开盘跳空拒绝","佣金","过户费","印花税","滑点"],
               [[r.start_session,r.end_session,r.valuation_rows,r.buy_fills,r.market_gate_rejected_signals,r.open_gap_rejections,
                 *[f"¥{r[k]:,.2f}" for k in ("commission","transfer_fee","stamp_tax","slippage_cost")]]]), "",
            "### 分年" if period=="yearly" else "### 分月", "",
            md(["期间",*[x.removeprefix("R30_") for x in EXPERIMENTS]],
               [[when,*[p(row[x]) for x in EXPERIMENTS]] for when,row in dates.iterrows()]), "",
            f"[四费用及全部边际差额]({stage}/cost_scenarios.csv) · [真实费用和价格裁剪]({stage}/realized_fee_verification.csv) · [各档分年和分月]({stage}/all_fee_period_returns.csv) · [逐日净值]({stage}/daily_nav.csv) · [净值图]({stage}/nav.png) · [回撤图]({stage}/drawdown.png) · [实际选股变化]({stage}/trade_attribution.csv) · [财富逐项对账]({stage}/lot_attribution.csv) · [分块推断]({stage}/paired_bootstrap.csv) · [经济门明细]({stage}/economic_gate.csv) · [集中度]({stage}/concentration.csv)", ""]


def decision_rows(rows, gates):
    decisions = []
    for code, factor in ECONOMIC.items():
        passes = [g.loc[code,"decision"]=="ECONOMIC_GATE_PASS" for g in gates]
        gains = [g.loc[code,f"wealth_{S0}"]>0 for g in gates]
        status = "满足本轮替代候选条件，仍需未审阅数据确认" if all(passes) else "有局部增量，继续观察" if any(gains) else "不支持"
        decisions.append({"experiment":code,"factor":factor,"historical_gate_pass":passes[0],"extension_gate_pass":passes[1],
                          "historical_delta_sharpe":float(rows[0].loc[code,"delta_sharpe"]),
                          "extension_delta_sharpe":float(rows[1].loc[code,"delta_sharpe"]),
                          "historical_delta_total_return":float(rows[0].loc[code,"delta_total_return"]),
                          "extension_delta_total_return":float(rows[1].loc[code,"delta_total_return"]),"decision":status})
    return decisions


def phase_evidence(root, stage, summary, gates):
    b = pd.read_csv(root/stage/"paired_bootstrap.csv").set_index("experiment")
    c = pd.read_csv(root/stage/"concentration.csv").set_index("experiment")
    t = pd.read_csv(root/stage/"lot_attribution.csv").query("fee == @S0").set_index("experiment")
    return [[code.removeprefix("R30_"), "历史" if stage.startswith("stage1") else "延伸",
             p(summary.loc[code,"delta_total_return"]), f"{summary.loc[code,'delta_sharpe']:+.3f}",
             f"[{b.loc[code,'delta_sharpe_p025']:+.3f}, {b.loc[code,'delta_sharpe_p975']:+.3f}]",
             f"{b.loc[code,'holm_p_one_sided']:.3f}", "/".join(p(gates.loc[code,f"wealth_{fee}"]) for fee in COSTS),
             int(gates.loc[code,"changed_top1_fills"]),f"{c.loc[code,'positive_months']}/{c.loc[code,'all_months']}",
             c.loc[code,"strongest_two_months"],p(c.loc[code,"exclude_strongest_2_months"]),
             f"¥{t.loc[code,'top5_absolute_changed_lots_signed_pnl_cny']:+,.0f}"] for code in ECONOMIC]



def observations(root, rows, gates):
    winners = [r.drop(index=[E0,NOISE])["delta_total_return"].idxmax() for r in rows]
    lines = []
    for stage, desc, summary, gate, code in zip(STAGES,PHASES,rows,gates,winners,strict=True):
        row, g = summary.loc[code], gate.loc[code]
        stats = pd.read_csv(root/stage/"paired_bootstrap.csv").set_index("experiment").loc[code]
        conc = pd.read_csv(root/stage/"concentration.csv").set_index("experiment").loc[code]
        lots = pd.read_csv(root/stage/"lot_attribution.csv").query("fee == @S0").set_index("experiment").loc[code]
        lines.append(f"{desc} 累计收益最高的经济候选为 {ECONOMIC[code]}，相对 E0 累计收益差 {row.delta_total_return*100:+.2f} 个百分点，"
                     f"ΔSharpe {row.delta_sharpe:+.3f}，Holm p={stats.holm_p_one_sided:.4f}，"
                     f"实际 Top1 成交变化 {int(g.changed_top1_fills)} 日。相对期末财富在 S0/S1/S2/S3 下分别为 "
                     + " / ".join(p(g[f"wealth_{fee}"]) for fee in COSTS)
                     + f"。去掉 {conc.strongest_two_months} 后，相对对数财富为 {p(conc.exclude_strongest_2_months)}。"
                     f"同笔股数路径的财富影响为 ¥{lots.common_quantity_cny:+,.2f}，增删仓位合计为 "
                     f"¥{lots.added_pnl_cny-lots.removed_pnl_cny:+,.2f}。")
    return lines


def render(_project, root, identity):
    document_paths = ("legacy_reproduction","v1_forward","seal_source_recheck","minute_factor_inputs","factors",
                      "fit","seed_account_sensitivity","accounts","preregistration")
    old,forward,repair,minutes,inputs,trained,sensitivity,counts,reg = (
        read(root,f"audit/{name}.json") for name in document_paths)
    rows = [pd.read_csv(root/s/"summary.csv").set_index("experiment") for s in STAGES]
    gates = [pd.read_csv(root/s/"economic_gate.csv").set_index("experiment") for s in STAGES]
    diag = pd.read_csv(root/"factors/factor_evidence_stage.csv").query("pool == 'SCORED_V1'").set_index(["stage","experiment"])
    decisions = decision_rows(rows, gates)
    redundancy = pd.read_csv(root/"factors/redundancy.csv")
    neighbor = redundancy.query("compare == 'h6_weighted_close_skew' and pool == 'SCORED_V1' and period == 'all'").set_index("stage")
    pd.DataFrame(decisions).to_csv(root/"factor_decisions.csv",index=False)
    qualified = [x["experiment"] for x in decisions if x["historical_gate_pass"] and x["extension_gate_pass"]]
    source = old["archive_reference"]
    stats = old["ensemble"]
    model_params = identity["model_params"]
    baseline_seeds = pd.read_csv(root/"audit/seed_rank_agreement.csv").query("experiment == @E0")
    seed_corr = baseline_seeds["mean_daily_rank_rho"]
    seed_top1 = baseline_seeds["top1_same_rate"]
    model = trained["actual_new_experiment_seed_fits"]
    models_reused = trained["reused_legacy_refit_models"]
    recovery = minutes.get("recovery",{})
    ratio = inputs["coverage"]
    flags = [f"- {key}={str(value).lower() if isinstance(value,bool) else value}" for key,value in FLAGS.items()]
    write_text(root/"README.md","\n".join(["# Round30 · baseline_v1","",*flags,"",
              "[正式报告](ROUND30_REPORT.md) · [复现命令](REPRODUCE.md) · [预注册](audit/preregistration.json) · [逐项结论](factor_decisions.csv)",""]))
    doc = ["# Round30 · 原生 baseline_v1 的独立增量检验", "",
           f"已完成 {counts['actual_main_books']} 套正式账户。本轮研究基准为 R30_E0_V1 / R1_00_baseline。"
           + ("双阶段经济门通过者为 " + "、".join(qualified) + "，仍需未审阅数据确认。" if qualified else "十个经济候选均未通过双阶段经济门，本轮证据不足以提出替代 v1。"),
           "", "2026 已经反复审阅，按延伸期解读。原 v1 来自历史筛选。固定预测路径的 Bootstrap 衡量本次成对账户的差额，研究过程中更早的筛选无法由此量化。", "",
           "## 基准与归档复现", "",
           f"单头 fs00263 / n50_d2，XGBRanker {model_params['n_estimators']} 棵深度 {model_params['max_depth']} 的树、学习率 {model_params['learning_rate']}，行列采样各 0.8，rank:ndcg / ndcg@3，原始 5 档相关性标签。训练标签为 label_exit_rule_net，以 actual_exit_date 检查每年开始前是否成熟。五个独立种子 17、42、73、101、202，逐日分数百分位取平均，Top1 同分按证券代码。", "",
           "六列顺序为 fb_limit_close_minute_ratio、h5_close_limit_retention、h1_last15m_volume_ratio、g0_amt_vs_5、ind_first_board_count_log、ind_stock_seal_quality_rank。", "",
           "每日先选 Top1，要求全市场上涨比例 ≥45%，D+1 开盘价 ÷ D 日未复权收盘价 −1 ∈ [−2%, +7%]，拒绝后当天空过。两个袖套初始各 ¥150,000，按买入前开盘估值的全账户 NAV ×30% 下单并受袖套现金约束。D+2 起按 close_from_d2 原规则退出。S0 买卖滑点各 12.3 bp，佣金 1 bp，过户费 0.1 bp，卖出印花税 5 bp。",
           "",
           f"五个归档种子各有 {stats['common']:,} 条预测，其样本、分数、日内排名和 Top1 均逐条一致。从原面板重训了无存档模型的五组年度模型，以归档预测和重建预测分别跑出逐日 NAV，两次日净值最大绝对差为 ¥{old['nav_max_abs_between_replays']:.2f}，交易事件差为 0。历史来源保留原始汇总报告，可直接核验平仓 {source['completed_trades']} 笔、期末 NAV ¥{source['final_asset']:,.2f}、MaxDD {percent(source['max_drawdown'])} 均一致。",
           "",
           f"正式共同面板产生 {model} 个新增列年度模型，E0 复用 {models_reused} 个已通过逐行校验的重建模型。2026 训练信号仅来自 2023–2025，最后标签成熟日为 {trained['year_2026_maturity']}，使用同一年度模型。阶段起点各自空仓，末日按可得价格估值。CAGR 用首末估值日的日历时间，Sharpe 用日收益样本标准差和 √252。新增因子缺失交给 XGBoost 原生处理。",
           "",
           f"预注册 SHA-256 {reg['sha256']}。[原始身份](audit/v1_identity.json) · [归档复现](audit/legacy_reproduction.json) · [样本与成熟日](audit/matched_folds.csv) · [末期未成熟标签](audit/pending_labels.csv)", ""]
    for stage, desc, summary in zip(STAGES,PHASES,rows,strict=True):
        doc.extend(phase_result(root,stage,desc,summary))
    doc.extend(["## 十个因子的结论", "",
                md(["因子","历史 ΔSharpe / Δ累计","延伸 ΔSharpe / Δ累计","结论"],
                    [[r["factor"],f"{r['historical_delta_sharpe']:+.3f} / {p(r['historical_delta_total_return'])}",
                      f"{r['extension_delta_sharpe']:+.3f} / {p(r['extension_delta_total_return'])}",r["decision"]] for r in decisions]), "",
                "经济门要求 ΔSharpe >0.05、日历 CAGR +1 个百分点、相对期末财富 +1%、最大回撤恶化 ≤2 个百分点，且真实成交改变、四费用相对财富均为正。历史还要求排除 2024 和 2025 后改善为正，延伸期的该项为 NOT_APPLICABLE。Δ累计为累计收益之差。相对财富按各阶段同费用的 E0 末值作除数。至少一个阶段 S0 相对财富为正、但未通过双阶段门槛的组标为局部观察。", "",
                md(["因子","阶段","Δ累计","ΔSharpe","ΔSharpe 95% CI","Holm p","S0/S1/S2/S3 相对财富","Top1 成交变化日","改善月数","最佳两月","去最佳两月相对对数财富","影响最大五笔变动净额"],
                   [r for stage, s, g in zip(STAGES,rows,gates,strict=True) for r in phase_evidence(root,stage,s,g)]), "",
                *[line for note in observations(root,rows,gates) for line in (note,"")]])
    for stage, desc, summary in zip(STAGES,PHASES,rows,strict=True):
        spa = read(root,f"{stage}/spa.json")["p_values"]
        interval = read(root,f"{stage}/noise_paired_bootstrap.json")["differentials"]["delta_sharpe_95"]
        n = summary.loc[NOISE]
        doc.extend([f"{desc}，十候选 Hansen SPA p 值（lower / consistent / upper）为 "
                    + " / ".join(f"{spa[k]:.3f}" for k in ("lower","consistent","upper"))
                    + f"。固定噪声 ΔSharpe {n.delta_sharpe:+.3f}，Δ累计 {p(n.delta_total_return)}，ΔSharpe 95% CI [{interval[0]:+.3f}, {interval[1]:+.3f}]。",""])
    doc.extend(["两阶段分别用同日期配对收益，循环区块 Bootstrap 使用 20 个交易日一块和 5,000 次抽样。固定噪声衡量增加第七列造成的重训扰动，剔除于 Holm、SPA 和晋级。", "",
                f"单种子账户状态为 {sensitivity['status']}，实际新增 {sensitivity['books']} 套。"
                + ("按触发规则跑原五个种子 S0 账户。[单种子增量](audit/seed_account_sensitivity.csv)" if qualified else "双阶段经济门未触发该检查。"),
                "", f"E0 原五个种子两两平均日内秩相关为 {seed_corr.min():.3f}–{seed_corr.max():.3f}，Top1 一致率 {percent(seed_top1.min())}–{percent(seed_top1.max())}。固定集成保留五个种子。[种子结果](audit/seed_rank_agreement.csv)", "",
                "## 因子与数据证据", "",
                md(["因子","先验","历史原始 / 共同 / 条件 IC","延伸原始 / 共同 / 条件 IC","条件 IC 天数（历史/延伸）","训练与预测合并覆盖"],
                   [[code.removeprefix("R30_"), "+" if DIRECTIONS[f]>0 else "−",
                     *[" / ".join(f"{diag.loc[(stage,code),k]:+.4f}" for k in ("raw_ic","raw_common_ic","conditional_ic")) for stage in STAGES],
                     " / ".join(str(int(diag.loc[(stage,code),"conditional_days"])) for stage in STAGES),
                     percent(ratio[f])] for code,f in ECONOMIC.items()]), "",
                "CHL20 用首板日前 20 个交易日、最多 19 个相邻日对，按日对截零开根，排除触限日。这是本项目的 A 股适配。[Abdi 与 Ranaldo](https://doi.org/10.1093/rfs/hhx084)", "",
                "行业大股因子用 D−1 的可得行业和总市值冻结前 30%，在 D 收盘后计算同行有效的日内收益。申万一级分类在 2021-12-13 起切换到当时发布的新版本，成员表使用已知与生效时间。论文和开源月频实现提供研究动机。[Hou](https://doi.org/10.1093/revfin/hhm003) · [IndRetBig](https://github.com/OpenSourceAP/CrossSection/blob/master/Signals/pyCode/Predictors/IndRetBig.py) · [申万行业切换日期](https://www.jjckb.cn/2021-12/22/c_1310387965.htm)", "",
                "N3 以 D 日官方开盘价起算，使用 48 个五分钟收益。11:29 分钟棒收盘对应 11:30，下午首个网格终点为 13:05。未知分钟与零 RV 均按定义保留为缺失。[Amaya 等](https://pure.au.dk/ws/files/67739582/rp13_41.pdf)", "",
                "旧 h6_weighted_close_skew 直接使用 Hermes VWCS 加权收盘偏度字段，项目没有该字段的可复算公式或经验证的时点记录。N3 可用官方开盘与固定 5 分钟对数收益重算。二者在旧列有值的已评分股票日上的描述性相关为 "
                + " / ".join(f"{neighbor.loc[stage,'pooled_spearman']:+.4f}（{int(neighbor.loc[stage,'pairs']):,} 对）" for stage in STAGES)
                + "，依次为历史、延伸阶段。旧列仅用于这项相关性检查。", "",
                f"Hermes 补齐 {repair.get('recovered_candidate_rows',0)} 个 7 月 24 日候选的封单记录，并重算当天行业内相对封单质量。扩展候选 {forward['forward_rebuilt_rows']:,} 个与独立准备的键一致。Round28 和 Round29 缓存覆盖全部 v1 训练预测键，重算缺失键各为 {inputs['migration']['round28']['recomputed_missing_keys']} 和 {inputs['migration']['round29']['recomputed_missing_keys']}。", "",
                f"AmazingData 归档分钟覆盖 {minutes['source_partitions']:,} 个交易日分区。重查 {recovery.get('attempted_stock_days',0)} 个股票日，下载 {recovery.get('download_files',0)} 个文件并恢复 {recovery.get('recovered_finite_stock_days',0)} 个数据点。尚有 {minutes['states'].get('DAILY_CLOSE_OR_OPEN_UNAVAILABLE_OR_MISMATCH',0)} 个股票日未通过日线开收盘核对，另有 {minutes['states'].get('ZERO_RV',0)} 个合法零 RV，均保留 NaN。十个经济配置均完成正式回测。", "",
                "S1/S2 在现金账本计入买入侧额外 10/20 bp 滑点，成交价仍受当日高低与涨跌停约束。S3 按卖出日计税，2023-08-28 前为 10 bp，此后 5 bp。阶段目录内 corporate_reference_gap_audit.csv 记录除权参考价差异，原始执行用 D 日收盘价。[财政部、税务总局公告](https://www.mof.gov.cn/jrttts/202308/t20230828_3904235.htm)", "",
                "[数据单位、时点和哈希](audit/data_requirements.json) · [因子输入](audit/factors.json) · [封单补齐](audit/seal_source_recheck.json) · [分钟检查](audit/minute_factor_inputs.json) · [正式成交覆盖](factors/account_factor_coverage.csv) · [年度覆盖和 IC](factors/factor_evidence_year.csv) · [月度覆盖和 IC](factors/factor_evidence_month.csv) · [共同样本和冗余](factors/redundancy.csv) · [分位和尾部](factors/quintiles_stage.csv)",""])
    write_text(root/"ROUND30_REPORT.md","\n".join(doc))
    copy = REPO/"configs/round30/REPRODUCE.md"
    write_text(root/"REPRODUCE.md",copy.read_text().replace("../../result/round30/","./"))
    write_json(root/"audit/release_verification.json", {"status":"COMPLETE","main_accounts":counts["actual_main_books"],
        "actual_fits":model,"legacy_refit_models":models_reused,"candidate_condition_both_phases":qualified,
        "preregistration_sha256":reg["sha256"],"report_sha256":sha256_file(root/"ROUND30_REPORT.md"),**FLAGS})
