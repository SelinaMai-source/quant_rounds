"""Assemble the frozen Round33 decision, comparative tables and release proof."""
import pandas as pd

from core.round27.io import copy_file,write_json
from core.round30_r7_v1.baseline import read
from core.stock_readonly import sha256_file

from .analysis import analyze
from .contract import BASELINE_STRATEGY_ID,BINARY,E0,FORMAL,HALF,MAIN_REFS,MATRIX,N3,NO_RISK,REPO,RESTORE,S0,STAGES
from .diagnostics import n3_attribution,risk_accounts
from .evidence import ear_evidence,old_filled_top1
from .verify import accounts,models

DOC="ROUND32_R7_V1_REPORT.md"
BRIEF="BRIEF_FOR_MEETING.md"
PERIODS=["2018–2025","2026-01-01 至 2026-11-30"]
LABELS={E0:"R7 E0",N3:"N3 Five（旧账本）","R31_NOISE_FIVE_ADD":"噪声 Five（旧账本）",
        "R31_NOISE_SCORE05":"噪声 SCORE05（旧账本）",
        HALF:"恒 0.5",BINARY:"仅开关",NO_RISK:"恒 1（旧账本）",RESTORE:"恢复两个拒单日"}
VERDICTS={"NOT_SUPPORTED":"不支持","OBSERVE_UNCERTAIN":"证据不足","BLOCKED_DATA":"数据受阻",
          "CANDIDATE_FOR_FORWARD_VALIDATION":"进入前向验证"}


def tab(head,body):
    return "\n".join(["| "+" | ".join(head)+" |","| "+" | ".join(["---"]*len(head))+" |",
                     *["| "+" | ".join(str(v) for v in row)+" |" for row in body]])


def pct(x):
    return "—" if pd.isna(x) else f"{x:+.2%}"


def money(x):
    return "—" if pd.isna(x) else f"¥{x:,.2f}"


def report(project,root,status,*,rebuild=True):
    if rebuild:
        choices=analyze(project,root,status)
        ear_evidence(root)
        old_filled_top1(project,root)
    else:
        choices=pd.read_csv(root/"factor_decisions.csv")
    n3_attribution(project,root)
    risk_accounts(project,root)
    accounts(root)
    model=models(project,root)
    for f in ("REPRODUCE.md","sources.md"):
        copy_file(root/f,REPO/"configs/round33_r7_v1"/f)
    results=[pd.read_csv(root/st/"summary.csv").set_index("experiment") for st in STAGES]
    fills=[pd.read_csv(root/st/"trade_attribution.csv").query("fee==@S0").set_index("experiment") for st in STAGES]
    boot=[read(root/st/"spa.json") for st in STAGES]
    execution=read(root/"audit/account_completion.json")
    q1=read(root/"audit/factor_Q1.json")
    n3=read(root/"diagnostics/n3_attribution.json")
    papers=read(root/"audit/data_manifest.json")
    active=choices.loc[choices.decision.eq("CANDIDATE_FOR_FORWARD_VALIDATION"),"experiment"].tolist()
    lead=("**没有候选可以替代正确的 R7 基准。**" if not active else "本轮通过的配置只进入后续前向验证。")
    lead+=(" EAR 两种接入都完成两阶段四费档回测。解禁压力因历史公告版本不足受阻。"
           " N3 的 2026 增量主要来自两次拒单所避免的亏损及相应资金路径。"
           " 风控诊断显示参与日期和仓位规模的作用在两阶段不同。")
    headline=[]
    for t,ph in zip(PERIODS,results,strict=True):
        b=ph.loc[E0]
        headline.append((t,pct(b.total_return),pct(b.cagr),f"{b.sharpe:.3f}",pct(b.max_dd),money(b.terminal_nav),int(b.completed_trades)))
    evidence=[]
    for item in choices.itertuples(index=False):
        vals=[]
        for d,tr in zip(results,fills,strict=True):
            if item.experiment not in d.index:
                vals += ["—"]*3
                continue
            r=d.loc[item.experiment]
            c=tr.loc[item.experiment]
            vals += [pct(r.relative_wealth),f"{r.delta_sharpe:+.3f}",int(c.actual_any_changed_days)]
        evidence.append((item.experiment,*vals,VERDICTS[item.decision]))
    stage_table=tab(["R7 E0 S0","累计","日历 CAGR","Sharpe","MaxDD","期末净值","平仓"],headline)
    candidates=tab(["配置","历史相对财富","历史 ΔSharpe","历史成交变化日","延伸相对财富","延伸 ΔSharpe",
                    "延伸成交变化日","判定"],evidence)
    riskrows=[]
    for title,d in zip(PERIODS,results,strict=True):
        for code in (E0,NO_RISK,HALF,BINARY):
            r=d.loc[code]
            riskrows.append((title,LABELS[code],pct(r.total_return),f"{r.sharpe:.3f}",pct(r.max_dd),
                f"{r.average_exposure:.2%}",int(r.completed_trades),money(r.terminal_nav)))
    risk_table=tab(["阶段","政策","累计","Sharpe","MaxDD","平均敞口","平仓","期末净值"],riskrows)
    n3_detail=pd.read_csv(root/"diagnostics/n3_four_dates.csv")
    n3tab=tab(["信号日","E0 股票","N3 股票","N3 成交结果","新增减删除交易净损益"],
        [(r.signal_date,r.e0_instrument_id,r.n3_instrument_id,
          "开盘涨停拒单" if r.n3_reason=="open_limit_up" else r.n3_status,
          money(r.exclusive_trade_wealth_delta)) for r in n3_detail.itertuples(index=False)])
    ranks=n3["rank_and_risk"]
    passive=", ".join(ranks["pre_risk_extra_top2_dates"])
    n3_text=(f"2026 S0 的 Top1 和每日原风险倍率完全相同。有效计划 Top2 变化 {len(ranks['top2_plan_changed_signals'])} 天。"
             f"全量风险前另有 {passive} 的排序变化，E0 当日倍率为 0。"
             f"四日交易合计 {money(n3['exclusive_four_date_net'])}，共同持仓股数、交易成本和期末估值等余额 "
             f"{money(n3['common_quantity_cash_terminal_residual'])}，账本终值共增加 {money(n3['n3_delta'])}。"
             f"恢复两个信号日的完整 E0 风险前排序后，原生诊断终值为 {money(n3['actual_restore_end'])}，"
             f"相对 E0 为 {money(n3['restore_delta_vs_e0'])}，比原 N3 低 {money(n3['n3_minus_restore_native'])}。")
    riskdiff=pd.read_csv(root/"diagnostics/risk_policy_comparisons.csv")
    rtable=tab(["阶段","比较","终值差","相对终值"],[
        (title,f"{LABELS[r.test]} vs {LABELS[r.reference]}",money(r.delta_terminal_wealth_cny),pct(r.relative_end_wealth))
        for title,st in zip(PERIODS,STAGES,strict=True) for r in riskdiff.loc[riskdiff.stage.eq(st)].itertuples(index=False)])
    risk_txt=("仅开关在历史期保留参与门、放开正倍率缩仓，终值升高，Sharpe 下降且回撤扩大。"
              "延伸期纳入原关闭日后，恒 1 的累计收益更高。"
              "恒 0.5 的延伸期 Sharpe 更高、回撤更低，其平均敞口仍与 E0 有差异。"
              "三项政策均使用独立现金、原整手和拒单约束，差额受资金与持仓路径影响。"
              "恒 1 仍按每名原 30%/10% 预算。月份和单笔剔除仅为静态贡献。")
    attr=[]
    for title,tr in zip(PERIODS,fills,strict=True):
        for code in [x for x in FORMAL if x in tr.index]:
            d=tr.loc[code]
            attr.append((title,code,int(d.top1_actual_change_days),int(d.top2_actual_change_days),
                         int(d.pure_plan_change_days),int(d.reject_change_days),money(d.both_side_replacement_net_cny),
                         money(d.quantity_effect_cny),money(d.delta_terminal_wealth_cny)))
    coverage=pd.read_csv(root/"factors/ear_coverage_rates_by_year.csv")
    stats=("四个候选进入同一个 Holm 检验族，两个解禁槽位以 p=1 保留。"
           f"SPA 仅含两个实际完成的 EAR 配置。历史和延伸 SPA consistent p 分别为 "
           f"{boot[0].get('p_values',{}).get('consistent',float('nan')):.4f}、{boot[1].get('p_values',{}).get('consistent',float('nan')):.4f}。"
           "四费档为同一时期和行情下的执行压力测试。2026 为此前多次查看的延伸期。"
           "2018–2021 包含原风险规则开发期。相对财富用同阶段同费用 NAV 比值，累计及年化百分点差列在费用表中。")
    detail_counts=(f"两阶段原生新跑 {execution['counts']['NATIVE_NEW']} 个账户（含 5 个固定诊断），"
                   f"核验后引用 {execution['counts']['VERIFIED_REFERENCE']} 个，数据受阻 {execution['counts']['BLOCKED_DATA']} 个。"
                   f"实际训练 {model['new_models']} 个 EAR Five 年度种子模型。原 R7 90 个及 N3/固定噪声各 45 个模型文件均核对哈希。"
                   "相同种子的输出在每个年度只有一条有效预测路径。Q2 45 个 Five 年度种子槽位未训练。"
                   f"另下载公开证据 {papers['new_originals']} 份及当前 Hermes 字段元数据，行情复用原件。")
    sections=[f"# Round33 · R7 新因子和交易归因\n\n{lead}",stage_table,candidates,
              "## EAR 与解禁\n\n"
              f"EAR 在 {q1['rows']:,} 个原候选股票日中有 {q1['finite']:,} 个有效值，"
              f"公告反应激活 {q1['active_stock_days']:,} 个，等待窗口完成 {q1['status_counts']['PENDING']:,} 个。"
              f"{int(coverage.zero.sum()):,} 个数值为零。全量键都满足 D 日真实收盘触限和 D 前 20 个交易日无收盘涨停。"
              "公告窗口只使用 b≤D−1 的已核验收益。数据覆盖和个股条件相关性控制原 E0、RET20 和报告年龄。"
              "已公告解禁是潜在流通资格，现有授权源不足以还原历史排期、修订和撤销，未把缺失当成零。",
              tab(["阶段","候选","Top1变化","Top2变化","仅计划变化","拒单变化","成功双边换股净差",
                   "共同股数贡献","终值增量"],attr),
              "历史阶段 EAR 的双边换股净差为正，全部账本终值仍低于 E0。现金路径改变了共同交易的股数和实际费用。"
              "两种接入的 2026 双边换股净差均为负。",
              "## N3 四日精确对账\n\n"+n3_text+"\n\n"+n3tab+"\n\n仅作事后归因。原预注册要求实际 Top1 变化，旧 N3 延伸期未达到。",
              "## clean_risk 诊断\n\n"+risk_table+"\n\n"+rtable+"\n\n"+risk_txt,
              "## 时点、统计和执行\n\nR31 SUE 标记为 PIT_UNVERIFIED。可见同 ID 版本的关键盈利、期间和公告日无变化。"
              "确有删除状态变化，独立原公告样本只能验证指定日期和数值。现存档案无法证明全部首发版本。"
              "未证明须修复的真实信号影响，未改写旧帐或重训 P1。EAR 的日期核验独立于 SUE 数值。\n\n"+
              stats+"\n\n"+detail_counts+
              "\n\n沿用竞价与同一日线开盘参考成交的限制。两阶段各以 30 万元、双袖套和空仓开始。"
              "期末未退出头寸使用阶段末价格估值。",
              "## 核查材料\n\n[会议简报](BRIEF_FOR_MEETING.md) · [复现命令](REPRODUCE.md) · [数据来源](sources.md) · "
              "[预注册](audit/preregistration.json) · [数据清单](audit/data_manifest.csv) · [缓存复用](audit/cache_reuse.csv) · "
              "[账户清单](audit/account_completion.csv) · [基准对账](audit/e0_parity.json) · [现金与费用对账](audit/native_reconciliation.csv) · "
              "[SUE 版本](audit/sue_version_audit.json) · [SUE 潜在关联](audit/sue_tombstone_dependency_screen.csv) · "
              "[解禁时点](audit/unlock_pit.json) · [EAR 条件信息](factors/ear_conditional_information.csv) · "
              "[EAR 覆盖率](factors/ear_coverage_rates_by_year.csv) · [公告样本](diagnostics/ear_event_samples.csv) · "
              "[原 Top1 审计](audit/old_filled_top1_gate.csv) · [风险倍率交易分组](diagnostics/risk_trade_groups.csv) · "
              "[六月和十月集中度](diagnostics/risk_month_concentration.csv) · [最大盈利交易](diagnostics/risk_tail_concentration.csv) · "
              "[N3 四日逐单](diagnostics/n3_four_dates.csv) · [N3 全财富对账](diagnostics/n3_attribution.json)"]
    for stage,title in zip(STAGES,PERIODS,strict=True):
        links={"汇总":"summary.csv","费用":"cost_scenarios.csv","逐日净值":"daily_nav.csv","年度":"yearly_returns.csv",
             "月度":"monthly_returns.csv","固定分段":"fixed_segments.csv","实际交易归因":"trade_attribution.csv",
             "配对区间":"paired_bootstrap.csv","经济门":"economic_gate.csv","净值图":"nav.png","回撤图":"drawdown.png"}
        sections.append(f"### {title}\n\n"+" · ".join(f"[{a}]({stage}/{b})" for a,b in links.items()))
    (root/DOC).write_text("\n\n".join(sections)+"\n",encoding="utf-8")
    (root/BRIEF).write_text(f"# Round33 · 会议简报\n\n{lead}\n\n"+stage_table+"\n\n"+candidates+
       "\n\n## N3\n\n"+n3_text+"\n\n## clean_risk\n\n"+risk_table+"\n\n"+risk_txt+
       "\n\n["+ "完整报告]("+DOC+")\n",encoding="utf-8")
    ix=[{"experiment":x,"role":"main","factor":f,"mode":m,"status":status.get(f,"COMPLETE"),
        "archive":MAIN_REFS.get(x),"auto_promote":False} for x,(f,m) in MATRIX.items()]
    ix.extend({"experiment":x,"role":"diagnostic","status":"VERIFIED_REFERENCE" if x==NO_RISK else "NATIVE_NEW","auto_promote":False}
              for x in (HALF,BINARY,NO_RISK,RESTORE))
    pd.DataFrame(ix).to_csv(root/"experiment_matrix.csv",index=False)
    write_json(root/"audit/release.json",{"status":"COMPLETE_WITH_BLOCKED_Q2","baseline":BASELINE_STRATEGY_ID,
        "models":model,"execution":execution,"decisions":choices[["experiment","decision"]].to_dict("records"),
        "report_sha256":sha256_file(root/DOC),"brief_sha256":sha256_file(root/BRIEF),"promoted":active})
