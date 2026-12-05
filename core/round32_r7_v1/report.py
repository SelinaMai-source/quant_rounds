"""Summaries, auditable artifact links and concise briefing."""
import pandas as pd

from core.round27.io import copy_file,write_json
from core.round30_r7_v1.baseline import read
from core.stock_readonly import sha256_file

from .analysis import analyze
from .contract import BASELINE_STRATEGY_ID,CONTROLS,E0,MATRIX,REPO,S0,STAGES
from .diagnostics import evidence

LABELS = {"P1":"同发行人可转债残差","P2":"已公告解禁压力","P3":"市场信息价格延迟"}
VERDICT = {"NOT_SUPPORTED":"不支持","LOCAL_IMPROVEMENT":"局部改善",
           "INSUFFICIENT_EVIDENCE":"证据不足","BLOCKED_PIT":"时点受阻","BLOCKED_DATA":"数据受阻",
           "CANDIDATE_FOR_FORWARD":"进入前向验证"}
TITLES = ("2018–2025","2026-01-01 至 2026-11-30")


def percent(x):
    return "—" if pd.isna(x) else f"{x:+.2%}"


def signed(x):
    return "—" if pd.isna(x) else f"{x:+.3f}"


def table(header,rows):
    return "\n".join(["| "+" | ".join(header)+" |","| "+" | ".join(["---"]*len(header))+" |",
                      *["| "+" | ".join(str(v) for v in r)+" |" for r in rows]])


def assess(row):
    if row.status.startswith("BLOCKED"):
        return "可用历史公告版本不足。连续强度和事件状态均未形成可靠输入。"
    a,b = row.hist_wealth_vs_state,row.extension_wealth_vs_state
    if a>0 and b>0:
        return "连续数值两阶段的 S0 期末财富均高于状态对照，仍需满足成本和统计条件。"
    if a<=0 and b<=0:
        return "连续数值两阶段 S0 均未超过状态对照。"
    return "连续数值只在一个阶段的 S0 超过状态对照，数值信息缺少跨期支持。"


def report(project,root,status,*,rebuild=True):
    if rebuild:
        result = analyze(project,root,status)
        evidence(project,root,status)
    else:
        result = pd.read_csv(root/"factor_decisions.csv")
    copy_file(root/"sources.md",REPO/"configs/round32_r7_v1/sources.md")
    copy_file(root/"REPRODUCE.md",REPO/"configs/round32_r7_v1/REPRODUCE.md")
    meta = read(root/"audit/pit_audit.json")
    accounts = read(root/"audit/account_completion.json")
    identity = read(root/"baseline_identity.json")
    fitrows,meta_rows,index = [],[],[]
    for code,(factor,mode) in MATRIX.items():
        path = root/"audit"/f"fit_{code}.json"
        if path.is_file():
            m = read(path)
            meta_rows.append({"experiment":code,**m})
            fitrows.append(pd.read_csv(root/"audit"/f"fit_rows_{code}.csv"))
        index.append({"experiment":code,"factor":factor,"mode":mode,"status":status.get(factor,"COMPLETE"),
                      "baseline_strategy_id":BASELINE_STRATEGY_ID,"state_control":CONTROLS.get(code),"auto_promote":False})
    fits = pd.concat(fitrows,ignore_index=True)
    fits.to_csv(root/"audit/model_reuse_and_training.csv",index=False)
    existing = fitrows and len(fits.loc[fits.model_action.ne("NO_IDENTIFIABLE_INPUT")])
    runtimes = {"original_r7_refs":identity["original_models"],"ten_model_references":existing,
                "actually_trained":int(fits.model_action.eq("TRAINED").sum()),
                "reused_run_cache":int(fits.model_action.eq("REUSED").sum()),
                "ten_skipped_years":int(fits.model_action.eq("NO_IDENTIFIABLE_INPUT").sum()),
                "all_rank_invariant":bool(fits.rank_invariance.all()),"exact_paths_all_one":bool(fits.exact_score_paths.eq(1).all()),
                "details":meta_rows}
    write_json(root/"audit/model_reuse_and_training.json",runtimes)
    pd.DataFrame(index).to_csv(root/"experiment_matrix.csv",index=False)
    panels,changes,stat = [],[],[]
    for s in STAGES:
        panels.append(pd.read_csv(root/s/"summary.csv").set_index("experiment"))
        changes.append(pd.read_csv(root/s/"trade_attribution.csv").query("fee==@S0").set_index("experiment"))
        stat.append(read(root/s/"spa.json"))
    baseline = []
    for t,p in zip(TITLES,panels,strict=True):
        b = p.loc[E0]
        baseline.append((t,percent(b.total_return),percent(b.cagr),f"{b.sharpe:.3f}",percent(b.max_dd),
                         f"¥{b.terminal_nav:,.2f}",f"{int(b.buy_fills)} / {int(b.completed_trades)}"))
    comparisons,attribution,bstat,remarks = [],[],[],[]
    for r in result.itertuples(index=False):
        title = LABELS[r.factor]
        data = []
        if r.status.startswith("BLOCKED"):
            data = ["—"]*6
        else:
            for p,t in zip(panels,TITLES,strict=True):
                b,a = p.loc[E0],p.loc[r.experiment]
                ctrl = p.loc[CONTROLS[r.experiment]]
                data.extend([percent(a.terminal_nav/b.terminal_nav-1),signed(a.sharpe-b.sharpe),
                             percent(a.terminal_nav/ctrl.terminal_nav-1)])
            for t,rows,s in zip(TITLES,changes,STAGES,strict=True):
                d = rows.loc[r.experiment]
                attribution.append((title,t,int(d.top1_actual_change_days),int(d.top2_actual_change_days),
                    int(d.actual_top2_set_change_days),int(d.new_fills),int(d.deleted_fills),
                    int(d.risk_multiplier_change_days)))
                statrow = pd.read_csv(root/s/"paired_bootstrap.csv").set_index("experiment").loc[r.experiment]
                bstat.append((title,t,f"{statrow.p_vs_e0:.4f}",f"{statrow.p_vs_state:.4f}",f"{statrow.holm_p_one_sided:.4f}"))
        comparisons.append((title,*data,VERDICT[r.status]))
        remarks.append(f"- **{title}**。{assess(r)}")
    completed = "、".join(LABELS[f] for f in LABELS if status[f]=="COMPLETE") or "无"
    blocked = "、".join(f"{LABELS[f]}（{VERDICT[status[f]]}）" for f in LABELS if status[f]!="COMPLETE") or "无"
    supported = result.loc[result.status.eq("CANDIDATE_FOR_FORWARD"),"factor"].map(LABELS).tolist()
    promoted = "、".join(supported) if supported else "无"
    lead = (f"已真实构建并回测 **{completed}**。受阻 **{blocked}**。"
            f"同时满足两阶段经济与统计要求、值得继续前向验证的因子为 **{promoted}**。"
            f"两阶段 E0 均通过原生逐账本复现，正式基准为 `{BASELINE_STRATEGY_ID}`。"
            "2026 年为此前已查看的延伸期。")
    tables = "\n\n".join((
        table(["R7 E0 · S0","累计","日历 CAGR","Sharpe","MaxDD","期末净值","买入 / 平仓"],baseline),
        table(["候选","历史 vs E0 财富","历史 ΔSharpe","历史 vs 状态财富",
               "延伸 vs E0 财富","延伸 ΔSharpe","延伸 vs 状态财富","判断"],comparisons),
        table(["候选","阶段","Top1 成交变更日","Top2 成交变更日","成交集合变更日",
               "新增交易","删除交易","风险倍率变化日"],attribution),
    ))
    details = "\n".join(remarks)
    gate_text = []
    detail_coverage = pd.read_csv(root/"factors/selection_and_fill_coverage.csv")
    cb_fills = detail_coverage.query("experiment==@E0 and factor=='P1' and pool=='ACTUALLY_FILLED' and month=='ALL' and rank=='ALL'")
    for row in result.itertuples(index=False):
        if row.status.startswith("BLOCKED"):
            continue
        hist,ext = (ph.loc[row.experiment] for ph in panels)
        base_hist,base_ext = (ph.loc[E0] for ph in panels)
        name = LABELS[row.factor]
        if row.hist_wealth_vs_e0>0 and not row.hist_econ_pass:
            gate_text.append(f"{name}历史期 Sharpe 提升 {signed(hist.sharpe-base_hist.sharpe)}，"
                             f"最大回撤由 {percent(base_hist.max_dd)} 扩大至 {percent(hist.max_dd)}，未过经济门槛。")
        if row.extension_econ_pass and not row.extension_test_pass:
            gate_text.append(f"{name}延伸期四档费用均改善，且通过经济门槛。实际成交集合只在"
                             f" {int(row.extension_changed_fill_days)} 天变化，统计检验未通过。")
            st = list(STAGES)[1]
            conc = pd.read_csv(root/st/"concentration.csv").set_index("experiment").loc[row.experiment]
            gate_text.append(f"描述性剔除延伸期贡献最大的 {conc.best_month} 后，{name}的相对财富为 "
                             f"{percent(conc.wealth_ex_best_month)}。")
    sections = [f"# Round32 · R7 因子结果\n\n{lead}\n\n{details}\n\n{tables}",
                f"## 执行与数据\n\n{accounts['completed']} / {accounts['planned']} 个账户通过原生执行和哈希校验。"
                f"原 R7 模型引用核验复用 {runtimes['original_r7_refs']} 个，本轮实际新增训练 {runtimes['actually_trained']} 个 Ten 模型。"
                f"{runtimes['ten_skipped_years']} 个配置年度缺少可识别新增输入，使用冻结 E0 作为该年度引用。"
                "五种子的一致预测路径在模型表中单列。各账户沿原双袖套和冻结 clean_risk 独立运行，现金、持仓、交易、费用和终值逐账本检查。"]
    sections.extend(gate_text)
    if status["P1"]=="COMPLETE":
        p = meta["P1"]
        sections.append(f"可转债从 {p['raw_bond_quote_rows']:,} 条真实日线筛得 {p['finite']:,} 个有效股票日、"
                        f"{p['issuers']} 个有效发行人。已核对 {p['verified_issuer_mapping']} 个债的发行人与正股，"
                        f"其中 {p['delisted_mapped']} 个已经退市。原始成交口径、付息邻域和缺失分类见审计。"
                        "D 收盘至次日开盘的价格变化在因子信息表中分开，策略交易收益从次日实际买入后计算。"
                        +"R7 E0 覆盖的实际买入为 "+"、".join(f"{int(a.valid)} / {int(a.rows)}" for a in cb_fills.itertuples())+"（历史期、延伸期）。")
    p = meta["P3"]
    sections.append(f"价格延迟 {p['finite']:,} / {p['stock_days']:,} 个股票日有效。"
                    f"归档价格输入核验 {p['raw_partitions_verified']} 个分片，弱拟合保持缺失。"
                    "该实现使用日频窗口与实际历史 A 股市场，不同于论文周频设计。")
    if status["P2"].startswith("BLOCKED"):
        sections.append("解禁实际下载 Hermes 五表，并对 AmazingData 解禁接口做了授权取数。"
                        "旧排期、旧数量及取消版本无完备记录，完整无事件覆盖也无法核验，故全部保留未知。"
                        "三个 Holm 槽位保留该因子的位置，账户未生成。")
    sections.append("## 配对统计与成本\n\n相对财富按同阶段、同费用 NAV 比值计算。"
                    "配对区块固定 20 个交易日、5,000 次、种子 17，候选取对 E0 和状态对照中较大的单侧 p 后做 Holm。"
                    f"实际执行的 SPA 序列为 {', '.join(stat[0]['alternatives']) or '无'}。"
                    f"历史与延伸的 SPA consistent p 为 {stat[0].get('p_values',{}).get('consistent',float('nan')):.4f}、"
                    f"{stat[1].get('p_values',{}).get('consistent',float('nan')):.4f}。"
                    "各费档在原生执行器实际计费，沿原同开盘成交假设。\n\n"+
                    table(["候选","阶段","单侧 p 对 E0","单侧 p 对状态","Holm p"],bstat))
    sections.append("## 核查表\n\n[会议简报](BRIEF_FOR_MEETING.md) · [复现](REPRODUCE.md) · "
                    "[数据来源](sources.md) · [可得性](availability_policy.md) · [预注册](audit/preregistration.json) · "
                    "[冻结源版本](audit/input_versions_frozen.json) · [现金与费用对账](audit/native_reconciliation.csv) · "
                    "[E0 逐账本复现](audit/e0_parity.json) · [数据清单](audit/data_manifest.csv) · [PIT 审计](audit/pit_audit.json) · [账户清单](audit/account_completion.csv) · "
                    "[训练明细](audit/model_reuse_and_training.csv) · [候选与成交覆盖](factors/selection_and_fill_coverage.csv) · "
                    "[因子信息](factors/factor_information.csv) · [因子覆盖](factors/coverage_by_year.csv)")
    for t,s in zip(TITLES,STAGES,strict=True):
        files = {"汇总":"summary.csv","四费用":"cost_scenarios.csv","月度":"monthly_returns.csv","年度":"yearly_returns.csv",
                 "逐日净值":"daily_nav.csv","净值图":"nav.png","回撤图":"drawdown.png","逐笔贡献":"lot_attribution.csv",
                 "交易归因":"trade_attribution.csv","集中度":"concentration.csv","贡献股票":"contributors.csv",
                 "配对区间":"paired_bootstrap.csv","费用核验":"realized_fee_verification.csv",
                 "状态对照费用":"vs_state_costs.csv","经济门":"economic_gate.csv"}
        sections.append(f"### {t}\n\n"+" · ".join(f"[{k}]({s}/{v})" for k,v in files.items()))
    main = root/"ROUND32_R7_V1_REPORT.md"
    brief = root/"BRIEF_FOR_MEETING.md"
    main.write_text("\n\n".join(sections)+"\n",encoding="utf-8")
    brief.write_text(f"# Round32 · 会议简报\n\n{lead}\n\n{tables}\n\n{details}\n\n"
                     +"\n".join(gate_text)+"\n\n"
                     "解禁需可验证的历史公告与更正版本，当前仅有今日可见的快照和不完整旧版本。"
                     "本轮保留原生产 R7。\n\n[正式报告](ROUND32_R7_V1_REPORT.md)\n",encoding="utf-8")
    write_json(root/"audit/release.json",{"status":"COMPLETE_WITH_BLOCKED_SLOTS" if any(v!="COMPLETE" for v in status.values()) else "COMPLETE",
        "accounts":accounts,"models":runtimes,"baseline":BASELINE_STRATEGY_ID,"factor_status":status,"promoted":supported,
        "report_sha256":sha256_file(main),"brief_sha256":sha256_file(brief)})
