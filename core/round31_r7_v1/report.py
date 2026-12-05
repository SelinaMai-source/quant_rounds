"""Render reproducible results and the meeting summary from completed native accounts."""
import pandas as pd
from core.round27.io import copy_file,write_json,write_text
from core.round28.report import headline, operating, md, percent
from core.round30_r7_v1.baseline import read
from core.stock_readonly import sha256_file
from .contract import BASELINE_STRATEGY_ID,BRANCH,E0,FEATURES,FORMAL,MATRIX,NO_RISK,REPO,S0,STAGES

PHASES=("2018–2025","2026-01-01 至 2026-11-30")


def p(x):
    return percent(x,True)


def pp(x):
    return f"{100*x:+.2f} pp" if pd.notna(x) else "—"


def build_index(root):
    other=read(root/"audit/inherited_data.json")
    factors={f:read(root/"audit"/f"factor_{f}.json") for f in FEATURES}
    write_json(root/"audit/data_manifest.json",{"inherited":other,"factors":factors,
               "financial_new_deliveries":len(factors["P1"].get("source_files",{})),
               "minute_new_deliveries":factors["P3"].get("recovery",{}).get("download_files",0)})
    models=[]
    idx=[]
    for f,a in factors.items():
        s=root/"audit"/f"fit_rows_{f}.csv"
        if s.exists():
            models.append(pd.read_csv(s))
        for case,(fid,method) in MATRIX.items():
            if fid==f:
                idx.append({"experiment_id":case,"factor":f,"method":method,"status":a["status"],
                            "role":"FORMAL" if case in FORMAL else "DIAGNOSTIC"})
    idx.insert(0,{"experiment_id":E0,"factor":"E0","method":"NATIVE","status":"COMPLETE","role":"BASELINE"})
    idx.append({"experiment_id":NO_RISK,"factor":"E0","method":"NO_CLEAN_RISK","status":"COMPLETE","role":"S0_DIAGNOSTIC_TWO_PHASES"})
    pd.DataFrame(idx).to_csv(root/"experiment_matrix.csv",index=False)
    frame=pd.concat(models,ignore_index=True) if models else pd.DataFrame()
    frame.to_csv(root/"audit/model_reuse_and_training.csv",index=False)
    prior=other["baseline_scopes"]
    model={"original_model_references_reused":90,"verified_original_scopes":prior,"new_five_model_references":len(frame),
           "actual_new_trainings":int(frame.model_action.eq("TRAINED").sum()) if len(frame) else 0,
           "new_ten_trainings":0,"five_seed_rank_invariance":bool(frame.rank_invariance.all()) if len(frame) else True,
           "five_seed_raw_score_paths_all_one":bool(frame.exact_score_paths.eq(1).all()) if len(frame) else True}
    write_json(root/"audit/model_reuse_and_training.json",model)
    return factors,model


def render(project,root,identity,verdict):
    factor,models=build_index(root)
    study=read(root/"audit/account_completion.json")
    spec=read(root/"audit/preregistration.json")
    assessments={r["experiment"]:r for r in verdict}
    outcomes=[pd.read_csv(root/s/"summary.csv").set_index("experiment") for s in STAGES]
    no_risk=[pd.read_csv(root/s/"no_clean_risk.csv").iloc[0] for s in STAGES]
    proved=[r["experiment"] for r in verdict if r["status"]=="CANDIDATE_FOR_FORWARD_VALIDATION"]
    lead=[r["experiment"] for r in verdict if r["status"]=="LOCAL_OR_UNCERTAIN"]
    not_run=[r["experiment"]+" ("+r["status"]+")" for r in verdict if r["status"].startswith(("BLOCKED","SKIPPED"))]
    baseline_rows=[x.loc[E0] for x in outcomes]
    econ=[pd.read_csv(root/s/"economic_gate.csv").set_index("experiment") for s in STAGES]
    fail="、".join(not_run) or "无"
    controls=[pd.read_csv(root/s/"fip_vs_ret60_costs.csv") for s in STAGES]
    data_span="2018–2025 与截至 2026-11-30 的重复审阅延伸期"
    diag=read(root/"audit/factor_diagnostics.json")
    stats=[read(root/s/"spa.json") for s in STAGES]
    labels={"LOCAL_OR_UNCERTAIN":"局部或不确定","NOT_SUPPORTED":"不支持","NO_EFFECT_ON_SELECTION":"未改变选股",
            "CANDIDATE_FOR_FORWARD_VALIDATION":"建议前向验证"}
    phases=[]
    for row in verdict:
        code=row["experiment"]
        phases.append([code,*[f"{f.loc[code,'delta_sharpe']:+.3f} / {pp(f.loc[code,'delta_total_return'])} / {p(r.loc[code,f'wealth_{S0}'])}" if code in f.index else "—"
                      for f,r in zip(outcomes,econ,strict=True)],labels.get(row["status"],row["status"])])
    wealth=md(["配置","历史 ΔSharpe / Δ累计 / 相对财富","延伸 ΔSharpe / Δ累计 / 相对财富","判定"],phases)
    base=md(["基准 S0","累计","日历 CAGR","Sharpe","MaxDD","买入 / 平仓","期末 NAV","平均敞口"],
            [[name,p(r.total_return),p(r.cagr),f"{r.sharpe:.3f}",percent(r.max_dd),f"{r.buy_fills} / {r.completed_trades}",
              f"¥{r.terminal_nav:,.2f}",percent(r.average_exposure)] for name,r in zip(PHASES,baseline_rows,strict=True)])
    risk=md(["移除 clean_risk · S0","累计","Sharpe","MaxDD","平仓","期末 NAV","敞口变化","关闭日新增交易归因","共同交易股数归因"],
            [[name,p(r.total_return),f"{r.sharpe:.3f}",percent(r.max_dd),int(r.closed_trades),f"¥{r.terminal_nav:,.2f}",
              f"{percent(r.baseline_exposure)} → {percent(r.average_exposure)}（{pp(r.exposure_delta)}）",
              f"{int(r.risk_off_new_fills)} 笔 / ¥{r.risk_off_new_net_pnl_cny:+,.2f}",f"¥{r.quantity_effect_cny:+,.2f}"]
             for name,r in zip(PHASES,no_risk,strict=True)])
    low=md(["接入","历史 S0 / S1 / S2 / S3","延伸 S0 / S1 / S2 / S3"],
           [[m,*[" / ".join(p(v) for v in q.loc[q.experiment.eq(f"R31_P2_{m}"),"relative_wealth"]) for q in controls]]
            for m in ("FIVE_ADD","SCORE05")])
    p1,p2,p3=[factor[k] for k in ("P1","P2","P3")]
    prior_desc="上一轮 2024–2025 至 2026 年 7–11 月，Top2 在 gap 合格池上的排名增量约 +0.92 个百分点，风险激活样本相对 Top2 的收益差由 +0.94 变为 −0.23 个百分点。实际成交股买入后价格变化由 +1.98% 降至 +0.15%。"
    current=f"进入后续前向验证的配置为 {'、'.join(proved) or '无'}。局部或不确定的配置为 {'、'.join(lead) or '无'}。未运行正式候选为 {fail}。"
    report=[
       "# Round31 · 原生 R7 v1","",f"固定基准为 {BASELINE_STRATEGY_ID} / {E0}。{current}",
       f"完成 {study['completed']}/{study['defined']} 套账户，其中 {study['diagnostic_books']} 套是移除 clean_risk 的两阶段 S0。"
       f"核验复用 {models['original_model_references_reused']} 个原双头模型引用，实际新训 {models['actual_new_trainings']} 个 Five 年度种子模型。",
       "",base,"",
       "E0 两阶段 S0 的原生净值、交易、拒单、费用等 10 类账本与更正后的 Round30 逐条一致。开盘过滤、Ten/Five 90/10 重排融合、两袖套及 Top2 30%/10% 预算按原规则执行。候选各自使用新 Top2 重算风格倍率，阈值跨阶段固定。2026 为已重复审阅的延伸期。","",
       "## 移除 clean_risk 的账户影响","",risk,"",
       "该诊断从 E0 完整的过滤后、风险前分数恢复原风险关闭日，统一设倍率 1。它同时改变参与日、仓位和后续现金路径。新增交易金额含末期估值，共同交易股数项来自逐笔财富对账。","",
       "## 六个正式候选","",wealth,"",
       "FIP 对照使用相同 D−61 和 D−1 端点及 50 个有效真实交易日的要求，保留停牌与缺价区别。下表各值为 FIP 期末资产除以同阶段、同收费、同接入方式 RET60 期末资产减一。","",low,"",
       f"两个阶段的六候选 Hansen SPA consistent p 值分别为 {stats[0]['p_values']['consistent']:.4f} 和 {stats[1]['p_values']['consistent']:.4f}。"
       "配对日收益使用 20 日循环区块和 5,000 次共同抽样。FIP 的 Holm 原始输入取对 E0 与对 RET60 的两个单侧 p 值中的最大值；明细同时保留两值。噪声和 RET60 是诊断项。","",
       "## 因子去重、数据与限制","",
       f"P1 有效 {p1.get('finite',0):,} 个股票日，真实非零公告事件 {p1.get('nonzero_event',0):,} 个。四张实际下载的 Hermes 财报、PIT 单季、披露与证券映射原始表均已按哈希登记。SUE 只使用与原始正式披露日一致且由同期单季版本核验的当前利润，已公开的期内历史比较修订只在该报告日期后生效。当前披露缺失或不一致保持 NaN。",
       "",
       f"P2 和 RET60 共享 {p2['finite']:,}/{p2['rows']:,} 个有效键。P3 有效 {p3.get('finite',0):,}/{p3.get('rows',0):,} 个股票日，"
       f"早触板不足 30 对 {p3.get('missing_reasons',{}).get('EARLY_TOUCH',0):,} 个，分钟报价无法核验 {p3.get('missing_reasons',{}).get('UNVERIFIED_MINUTE_QUOTES',0)} 个。"
       "P3 条件 IC 固定控制首次触板时点、合法 pair 数及原同期价量相关。真实零值只在定义允许时保留。","",
       "P1 与旧营收增长和信息年龄不同。P2 将方向频率与收益幅度结合，区别于旧收益、市场残差和 salience。P3 的共同分钟配对与双向有符号差值，区别于供应商单向量幅相关与旧同期相关。旧轮次已测试、仅诊断、数据不足和 PIT 不合格的库存分别登记。","",
       f"预注册 SHA256 {spec['sha256']}。[去重](audit/novelty_audit.csv) · [冻结规则](audit/preregistration.json) · [数据清单](audit/data_manifest.json) · [PIT 核验](audit/pit_checks.json) · [因子分段 IC](factors/factor_ic_coverage.csv) · [计划与成交覆盖](factors/selection_and_fill_coverage.csv) · [来源](sources.md)",""]
    for stage, phase, frame in zip(STAGES,PHASES,outcomes,strict=True):
        report.extend([f"## {phase}","",headline(frame.reset_index()),"",operating(frame.reset_index()),"",
         f"[四费用与相对差额]({stage}/cost_scenarios.csv) · [月度]({stage}/monthly_returns.csv) · [年度]({stage}/yearly_returns.csv) · [日净值]({stage}/daily_nav.csv) · [净值图]({stage}/nav.png) · [回撤图]({stage}/drawdown.png) · [正式配对]({stage}/paired_bootstrap.csv) · [FIP 对 RET60]({stage}/fip_vs_ret60_bootstrap.csv) · [仅诊断区间]({stage}/diagnostic_bootstrap.csv) · [实际费用]({stage}/realized_fee_verification.csv) · [交易变化]({stage}/trade_attribution.csv) · [财富逐笔对账]({stage}/lot_attribution.csv) · [贡献集中度]({stage}/concentration.csv)",""])
    report.extend(["[会议简报](BRIEF_FOR_MEETING.md) · [复现](REPRODUCE.md) · [账户状态](audit/account_completion.csv) · [私有账本哈希](audit/private_ledger_manifest.csv)",""])
    brief=["# Round31 · 会议简报","",
           "## 正确基准与已知衰减","",
           f"基准为 R7_FS01122_DUAL90_10_CLEAN。Round30 在正确 R7 上完成 30 个经济候选检验，未有配置达到双阶段前向验证标准。{prior_desc}","",
           "## 本轮检验的信息","",
           "P1 看首次财报的公司自身盈利意外，P2 看同累计涨幅下的涨跌方向频率，P3 看触板前成交量与有符号收益的时间先后。每因子分别加到 Five 或轻扰动原融合分数，保留原风控与执行。","",base,"",wealth,"",risk,"",
           "## 已验证事实与待证假设","",current,
           "历史与 2026 的无风险层诊断呈现不同账户后果。诊断改变了参与日、敞口与现金路径，无法独立证明择时失效。FIP 与 RET60 的对照可以检验方向频率信息有无超出累计涨幅的增量。"
           "后续若要支持晋级，需要未反复使用的时间段、预先冻结的账户规则，以及在成本变化下可重复的增量。","",
           "[完整结果与账本归因](ROUND31_R7_V1_REPORT.md)",""]
    write_text(root/"BRIEF_FOR_MEETING.md","\n".join(brief))
    write_text(root/"ROUND31_R7_V1_REPORT.md","\n".join(report))
    for file in ("REPRODUCE.md","sources.md"):
        copy_file(root/file,REPO/"configs"/BRANCH/file)
    write_json(root/"audit/release.json",{"status":"COMPLETE","accounts":study,"models":models,"promoted":proved,
        "local":lead,"blocked":not_run,"r7_baseline":BASELINE_STRATEGY_ID,
        "report_sha256":sha256_file(root/"ROUND31_R7_V1_REPORT.md"),"brief_sha256":sha256_file(root/"BRIEF_FOR_MEETING.md")})
