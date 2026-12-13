"""Read audited native books and create a Markdown report made only of tables."""
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from core.round27.io import write_json, write_text
from core.round30_r7_v1.baseline import read
from core.round30_r7_v1.contract import COSTS,S0,STAGES
from core.round35_r7_v1.contract import E0, HEADS
from core.stock_readonly import sha256_file

from .native import FIELDS, FIXED, PRIMARY, SHARED, book_path, configs, primary
from .statistics import comparisons

FIELD_NOTES={
"g_prim_px_vol_corr":("日内价量同步","分钟收盘对数差与同分钟成交额 Pearson","无量纲相关","core/round28_1/bridge.py","Hermes 分钟"),
"fb_close_seal_streak_norm":("收盘连续封板","末尾连续收于涨停的分钟数除以有效全日分钟数","比例","src/first_board_hermes/single_model.py","Hermes 分钟"),
"fb_last30_amount_ratio":("尾盘成交集中度","最后 30 分钟成交额除以全日分钟成交额","比例","src/first_board_hermes/single_model.py","Hermes 分钟"),
"h5_last_first_limit_value_change_sym":("封单金额首末变化","末次和首次涨停封单金额的对称变化","比例","core/round28_1/bridge.py","Hermes 涨停事件"),
"h1_consistent_buy_ratio":("一致买入比","供应商 PCV 原生列按股票日连接，窗口由源定义","供应商比率","core/round28_1/bridge.py","Hermes 微观结构"),
"h1_last15m_volume_ratio":("尾盘 15 分钟量比","供应商 BCVP_15MIN 原生列按股票日连接","供应商比率","core/round28_1/bridge.py","Hermes 微观结构"),
"h4_large_net_to_turnover":("大单净流占比","大单净流金额除以资金流表成交金额，零分母为缺失","比例","core/round28_1/bridge.py","Hermes 资金流"),
"h4_retail_net_to_turnover":("小单净流占比","散户净流金额除以资金流表成交金额，零分母为缺失","比例","core/round28_1/bridge.py","Hermes 资金流"),
"g0_amount_log":("成交额对数","log1p 当日成交额，负或缺失源数据不填零","对数元","src/first_board_hermes/dataset.py","Hermes 日行情"),
"g0_amt_vs_5":("当日相对五日成交额","当日成交额除以前五交易观测均值","比例","src/first_board_hermes/dataset.py","Hermes 日行情"),
"g1_ret_5":("五日价格变化","后复权收盘除以个股五个交易观测之前收盘减 1","小数收益","src/first_board_hermes/dataset.py","Hermes 复权日行情"),
"g3_days_since_limit":("离上次收盘涨停","距上次收于涨停的个股观测数；没有历史事件记 −1","交易观测数","src/first_board_hermes/dataset.py","Hermes 日行情"),
"ind_seal_rate_excess":("行业超额封板率","行业触及涨停后收于涨停比例减全市场同口径比例","比例差","core/round28_1/bridge.py","Hermes 行业成分和涨停事件"),
"d1_open_gap":("次日开盘缺口","次日开盘相对参照前收的比例差，启用原存档与真实开盘各口径","小数收益","core/round30_r7_v1/inputs.py","Hermes 开盘与昨收"),
}


def csv(root,name,rows):
    df=pd.DataFrame(rows)
    write_text(root/f"{name}.csv",df.to_csv(index=False))
    return df


def daily_actions(path,top,risk,nav):
    plans=pd.read_parquet(path/"plans.parquet")
    orders=pd.read_parquet(path/"orders.parquet")
    filled=orders.loc[orders.status.eq("FILLED")].copy()
    filled["lot"]=list(zip(filled.side,filled.instrument_id,filled.quantity,strict=True))
    fills=filled.groupby("execution_date").lot.agg(lambda s:tuple(sorted(s)))
    orders=orders[orders.execution_date.notna()].copy()
    orders["event_key"]=list(zip(orders.side,orders.instrument_id,orders.status,orders.quantity.fillna(0),strict=True))
    ordered=orders.groupby("execution_date").event_key.agg(lambda s:tuple(sorted(s)))
    top=top.groupby("signal_date",sort=False).instrument_id.agg(tuple)
    risk=risk.set_index("signal_date").allocation_multiplier
    return pd.DataFrame({"top2":top,"risk":risk,"fill":fills,"orders":ordered}).reindex(nav.index)


def metrics(folder):
    row=read(folder/"summary.json")
    nav=pd.read_parquet(folder/"nav.parquet").set_index("trade_date")
    trade=pd.read_parquet(folder/"trades.parquet")
    cost=pd.read_parquet(folder/"costs.parquet")
    rets=nav.daily_return.fillna(0)
    down=np.minimum(rets.to_numpy(),0)
    sd=rets.std()
    tail=max(1,int(np.ceil(.05*len(rets))))
    ex=rets.nsmallest(tail)
    loss=trade.loc[trade.net_pnl.lt(0),"net_pnl"]
    win=trade.loc[trade.net_pnl.gt(0),"net_pnl"]
    amount=row["terminal_nav"]-300000
    realized=float(trade.net_pnl.sum())
    assert abs(amount-realized-row["unrealized_pnl"])<1e-5
    explicit=float(cost[["commission","transfer_fee","stamp_tax"]].sum().sum())
    slippage=float(cost.slippage_cost.sum())
    draw=-row["max_dd"]
    return nav,{"nav":row["terminal_nav"],"net_profit":amount,"net_return":row["total_return"],
                "cagr":row["cagr"],"volatility":sd*np.sqrt(252),"sharpe":rets.mean()/sd*np.sqrt(252) if sd else np.nan,
                "sortino":rets.mean()*np.sqrt(252)/np.sqrt(np.mean(down**2)) if np.any(down) else np.nan,
                "mdd":draw,"calmar":row["cagr"]/draw if draw else np.nan,
                "es95":max(0,-ex.mean()),"win_rate":row["win_rate"],"profit_loss_ratio":win.mean()/(-loss.mean()) if len(loss) else np.nan,
                "trade_count":row["completed_trades"],"holding_sessions":row["average_holding_sessions"],
                "turnover":row["turnover"],"cost":explicit+slippage,"explicit_cost":explicit,"slippage":slippage,
                "commission":row["commission"],"transfer":row["transfer_fee"],"stamp_tax":row["stamp_tax"],
                "rejected_orders":row["rejected_orders"],"exposure":row["average_exposure"],
                "cash_days":int(nav.market_value.eq(0).sum()),"realized":realized,
                "terminal_open":row["terminal_positions"],"unrealized":row["unrealized_pnl"],
                "gross_profit":amount+explicit+slippage,"working_days":len(nav)}


def path_ret(r):
    return float(np.expm1(np.log1p(r).sum()))


def collect(root,old):
    protocol=read(root/"protocol.json")
    reuse=read(root/"reuse_manifest.json")
    mapping=reuse["configurations"]
    data=root/"private/strategies"/E0
    e0risk=pd.read_parquet(data/"daily_risk.parquet")
    e0top=pd.read_parquet(data/"pre_risk_fused.parquet").groupby("signal_date").head(2)
    execution_rows=[]; book_index=[]; period_rows=[]; comparison=[]; derived=[]
    for stage in STAGES:
        for fee in COSTS:
            anchor=book_path(root,stage,fee,E0)
            nav,base=metrics(anchor)
            base_actions=daily_actions(anchor,e0top,e0risk,nav)
            statistics={}
            for code in mapping:
                for risk in ((PRIMARY,) if code==E0 or code.startswith("joint_drop_") else (PRIMARY,FIXED)):
                    path=book_path(root,stage,fee,code,risk)
                    if not (path/"summary.json").is_file():
                        continue
                    n,m=metrics(path)
                    pd.testing.assert_index_equal(nav.index,n.index)
                    record={"stage":stage,"fee":fee,"experiment":code,"risk":risk,
                            "origin":"REPLAYED_EXACT_E0" if code==E0 else "REUSED_FIXED_RISK" if path.is_symlink() else "NEW_NATIVE",
                            "retention_profit":base["nav"]-m["nav"],"retention_pp":(base["net_return"]-m["net_return"])*100,
                            "cagr_diff_pp":(base["cagr"]-m["cagr"])*100,
                            "risk_protection_pp":(m["mdd"]-base["mdd"])*100,
                            **m,**{f"e0_{k}":v for k,v in base.items()},
                            **{f"drop_minus_e0_{k}":v-base[k] for k,v in m.items()}}
                    execution_rows.append(record)
                    packed=read(path/"summary.json")["books"]
                    book_index.append({"stage":stage,"fee":fee,"experiment":code,"risk":risk,
                         "receipt_sha256":sha256_file(path/"summary.json"),
                         **{p.removesuffix(".parquet")+"_sha256":v["sha256"] for p,v in packed.items()}})
                    if fee!=S0 or code==E0:
                        continue
                    state=root/"private/states"/code
                    top=pd.read_parquet(state/"top2.parquet")
                    allocation=pd.read_parquet(state/"risk.parquet") if risk==PRIMARY else e0risk
                    activity=daily_actions(path,top,allocation,n)
                    change={k:activity[k].eq(base_actions[k]) | (activity[k].isna() & base_actions[k].isna()) for k in activity}
                    nrets=n.daily_return.fillna(0)
                    erets=nav.daily_return.fillna(0)
                    if risk==PRIMARY and code in {primary(f) for f in FIELDS}:
                        field=next(f for f in FIELDS if code==primary(f))
                        statistics[field]=np.log1p(erets.to_numpy())-np.log1p(nrets.to_numpy())
                    for freq,scope in (("Y","YEAR_CONTINUOUS"),("M","MONTH_CONTINUOUS")):
                        periods=n.index.to_period(freq)
                        for group in periods.unique():
                            sample=periods==group
                            r0,r1=path_ret(erets[sample]),path_ret(nrets[sample])
                            period_rows.append({"stage":stage,"fee":fee,"experiment":code,"risk":risk,
                                      "window":scope,"period":str(group),"e0_return":r0,"delete_return":r1,
                                      "retention_pp":(r0-r1)*100,
                                      **{f"{k}_changed_days":int((~v[sample]).sum()) for k,v in change.items()},
                                      "participation_changed_days":int((activity.risk[sample].fillna(0).gt(0)!=
                                                    base_actions.risk[sample].fillna(0).gt(0)).sum())})
            if fee==S0:
                assert list(sorted(statistics))==sorted(FIELDS)
                comparison.extend({"stage":stage,**x} for x in comparisons(
                    np.column_stack([statistics[f] for f in FIELDS]),nav.index.year.to_numpy(),FIELDS,protocol["statistics"]))
    acct=csv(root,"accounts",execution_rows)
    csv(root,"native_receipts",book_index)
    period=csv(root,"continuous_periods",period_rows)
    tests=csv(root,"paired_growth",comparison)
    old_period=pd.read_csv(old/"factor_head_ablation_returns.csv").query("type == 'YEAR_CASH_RESET'")
    audited=[]
    for item in old_period.itertuples():
        folder=old/item.stage/"books"/S0/f"{item.head}_drop_{item.field}"
        predecessor=folder.parent/E0
        md=read(folder/"summary.json");base=read(predecessor/"summary.json")
        assert md["books"]["nav.parquet"]["sha256"]==sha256_file(folder/"nav.parquet")
        assert base["books"]["nav.parquet"]["sha256"]==sha256_file(predecessor/"nav.parquet")
        assert abs(md["terminal_nav"]-item.drop_ending_nav)<1e-7
        audited.append({"head":item.head,"field":item.field,"year":item.period,"window":"YEAR_CASH_RESET",
                        "risk":FIXED,"e0_nav":item.e0_ending_nav,"delete_nav":item.drop_ending_nav,
                        "retention_pp":item.retention_return*100})
    csv(root,"verified_year_cash_reset",audited)
    pair=acct[acct.risk.eq(PRIMARY)&acct.experiment.ne(E0)].merge(
         acct[acct.risk.eq(FIXED)],on=["stage","fee","experiment"],suffixes=("_policy","_fixed"))
    path=pair[["stage","fee","experiment"]].copy()
    path["d_total_pp"]=pair.retention_pp_policy
    path["d_score_pp"]=pair.retention_pp_fixed
    path["d_risk_path_pp"]=(pair.net_return_fixed-pair.net_return_policy)*100
    assert np.allclose(path.d_total_pp,path.d_score_pp+path.d_risk_path_pp,rtol=0,atol=1e-10)
    risk=csv(root,"risk_paths",path)
    paired=[]
    groups=read(root/"groups.json")
    lookup=acct[acct.risk.eq(PRIMARY)].set_index(["stage","fee","experiment"])
    for entry in groups["pairs"]:
        i,j=entry["first"],entry["second"]
        code=f"joint_drop_{'_'.join(sorted((i,j),key=FIELDS.index))}"
        for stage in STAGES:
            for fee in (S0,"S2_BUY_PLUS_20BP"):
                base=lookup.at[(stage,fee,E0),"net_return"]
                a=lookup.at[(stage,fee,primary(i)),"net_return"]
                b=lookup.at[(stage,fee,primary(j)),"net_return"]
                both=lookup.at[(stage,fee,code),"net_return"]
                paired.append({"stage":stage,"fee":fee,"first":i,"second":j,"training_rho":entry["median_rho"],
                               "e0_return":base,"delete_i":a,"delete_j":b,"delete_both":both,"interaction_pp":(base-a-b+both)*100})
    interaction=csv(root,"interactions",paired)
    return acct,period,tests,risk,interaction


def table(cols,rows):
    def cell(x):
        if x is None or (not isinstance(x,str) and pd.isna(x)):
            return "NA"
        return str(x).replace("|","&#124;").replace("\n"," ")
    return ["| "+" | ".join(map(cell,cols))+" |","| "+" | ".join(["---"]*len(cols))+" |",
            *["| "+" | ".join(map(cell,row))+" |" for row in rows],""]


def fmt(v,s="+.2f"):
    return "NA" if pd.isna(v) else format(v,s)


def run(repo,root,old):
    acct,period,tests,risk,interactions=collect(root,old)
    phases=list(STAGES)
    core=acct[acct.experiment.isin(set(configs()))]
    core_s0=core[core.fee.eq(S0)]
    assert len(core_s0)==162
    base=core[core.experiment.eq(E0)].set_index(["stage","fee"])
    assert len(base)==8
    mode=acct[acct.risk.eq(PRIMARY)&acct.experiment.isin([primary(f) for f in FIELDS])]
    key={primary(f):f for f in FIELDS}
    main=mode[mode.fee.eq(S0)].assign(field=lambda p:p.experiment.map(key)).copy()
    main["return_rank"]=main.groupby("stage").retention_pp.rank(ascending=False,method="min").astype(int)
    main["risk_rank"]=main.groupby("stage").risk_protection_pp.rank(ascending=False,method="min").astype(int)
    stable=period[period.window.eq("YEAR_CONTINUOUS") & period.risk.eq(PRIMARY)]
    stable=stable[stable.experiment.isin(key)].assign(field=lambda p:p.experiment.map(key))
    stable["annual_rank"]=stable.groupby("period").retention_pp.rank(ascending=False,method="min")
    stage1=main[main.stage.eq(phases[0])].sort_values("return_rank").set_index("field")
    stage2=main[main.stage.eq(phases[1])].set_index("field")
    primary_tests=tests[tests.block.eq(20)].set_index(["stage","field"])
    rankings=[]
    for f,r in stage1.iterrows():
        x=stage2.loc[f]
        a=stable[stable.field.eq(f)]
        yy=a[a.stage.eq(phases[0])]
        tt=primary_tests.loc[(phases[0],f)]
        uu=primary_tests.loc[(phases[1],f)]
        cost=mode[mode.experiment.eq(primary(f))]
        positive=yy[yy.retention_pp.gt(0)]
        tags=[]
        if r.retention_pp>0: tags.append("历史正增量")
        if r.retention_pp*x.retention_pp<0: tags.append("时期依赖")
        elif r.retention_pp>0 and x.retention_pp>0: tags.append("跨期同向正增量")
        if r.risk_protection_pp>0 and x.risk_protection_pp>0: tags.append("跨期风险保护")
        if r.retention_pp<0: tags.append("历史负贡献")
        if not np.isfinite(tt.p_holm) or tt.p_holm>=.05: tags.append("校正后证据不足")
        if (r.retention_pp>0 and x.retention_pp>0 and len(positive)>=5
                and len(cost)==8 and cost.retention_pp.gt(0).all() and tt.p_holm<.05 and tt.ci_low_bp>0):
            tags.append("核心候选")
        rankings.append({"field":f,"experiment":primary(f),"rank_2018_2025":r.return_rank,
           "r2018_2025_pp":r.retention_pp,"cny_2018_2025":r.retention_profit,"cagr_2018_2025_pp":r.cagr_diff_pp,
           "mdd_2018_2025_pp":r.risk_protection_pp,"risk_rank_2018_2025":r.risk_rank,
           "rank_2026":x.return_rank,"r2026_pp":x.retention_pp,"cny_2026":x.retention_profit,"cagr_2026_pp":x.cagr_diff_pp,
           "mdd_2026_pp":x.risk_protection_pp,"risk_rank_2026":x.risk_rank,
           "rank_ci":f"{tt.rank_low:g}–{tt.rank_high:g}","top3_probability":tt.top3_probability,
           "ci_2018_2025":f"{tt.ci_low_bp:+.2f}～{tt.ci_high_bp:+.2f}","p_holm_2018_2025":tt.p_holm,
           "ci_2026":f"{uu.ci_low_bp:+.2f}～{uu.ci_high_bp:+.2f}","p_holm_2026":uu.p_holm,
           "positive_years":len(positive),"evaluated_years":len(yy),"year_median_pp":yy.retention_pp.median(),
           "worst_year":yy.loc[yy.retention_pp.idxmin(),"period"],
           "annual_rank_span":f"{yy.annual_rank.min():g}–{yy.annual_rank.max():g}",
           "max_positive_share":positive.retention_pp.max()/positive.retention_pp.sum() if len(positive) else np.nan,
           "fees_positive_of_8":int(cost.retention_pp.gt(0).sum()),"tags":"、".join(tags)})
    rank=csv(root,"field_rankings",rankings)
    pred=(root/"prediction_status.json").is_file()
    raw=pd.read_csv(root/"raw_ic.csv").query("scope == 'RAW_CANDIDATES'") if pred else pd.DataFrame()
    protocol=read(root/"protocol.json")
    counts=Counter(acct.origin)
    note=[
       ["基准",f"`{protocol['strategy']}`，14 唯一字段，27 输入位置，40 独立删减＋E0"],
       ["样本", "2018–2025 与 2026-01-01 至 2026-11-30，均从 30 万元空仓开账；历史诊断，未用于再调参"],
       ["身份",f"代码起点 `{protocol['base']}`；数据 `{read(root/'reuse_manifest.json')['original']['data_version']}`"],
       ["模型","Five 14 字段、label_e2_net、next2_date、5 分箱、NDCG@1；Ten 13 字段、label_exit_rule_net、actual_exit_date、10 分箱、NDCG@2；每年仅过去 3 年且跨年未成熟标签剔除；固定 17/42/73/101/202"],
       ["执行","原 complete-case 掩码；d1_open_gap≥−0.01；同日重排；Ten 90%/Five 10%；原生 Top2、现金、订单、拒单、费用和尾仓"],
       ["主/对照", "主结果按新 Top2 重算，阈值 0.323333/0.599333 固定；对照固定 E0 日风险；E0 等价风险仅记一份"],
       ["正负号","保留利润或百分点为 E0−删除；风险保护为删后回撤幅度−E0；增长 CI 单位 bp/日"],
       ["统计","按共同日期计算 log(1+日收益)差，年份内共同 stationary bootstrap 2000 次，主块 20 日另列 10/40；双侧 HAC 20 日、14 个主比较的 Holm"],
       ["账户来源", f"{len(acct)} 份原生逻辑账户；E0 复跑 {counts['REPLAYED_EXACT_E0']}，复用固定风险 {counts['REUSED_FIXED_RISK']}，新增 {counts['NEW_NATIVE']}"],
       ["预测状态","20 次置换、IC、SHAP 完成" if pred else "置换仍运行；预测表暂缺"],
       ["更新（UTC）",datetime.now(timezone.utc).date().isoformat()],
       ["总证据","[冻结合同](protocol.json) · [复用](reuse_manifest.json) · [原生账本指纹](native_receipts.csv) · [资金、风险和执行明细](accounts.csv)"],
    ]
    lines=table(["口径/状态","值"],note)
    add=lambda headers,rows:lines.extend(table(headers,rows))
    dictionary=[]
    for field in FIELDS:
        cn,formula,unit,src,domain=FIELD_NOTES[field]
        values=raw[raw.field.eq(field)&raw["head"].eq("five")] if pred else None
        cov=float((values.coverage*values.raw_rows).sum()/values.raw_rows.sum()) if values is not None else None
        dictionary.append([field,cn,formula,unit,"次交易日开盘" if field=="d1_open_gap" else "信号日收盘后",
                           "Five/Ten" if field in SHARED else "仅 Five",
                           "模型独立删减；开盘硬过滤、竞价风险上下文保持原值" if field=="d1_open_gap" else "审查在本基准执行未见直接引用",
                           fmt(cov,".2%"),domain,f"[源码](../../{src})"])
    add(["字段","经济含义","公式/源定义","单位","最早可见","归属","规则通道","打分前原候选覆盖","同源","来源"],dictionary)
    add(["2018–25 排名","字段","主删减","保留利润（元）","保留收益（pp）","CAGR 差（pp）","排名 95% 区间","前三频率","增长 CI (bp/日)","Holm p","2026 排名","2026 保留利润（元）","2026 保留收益（pp）","2026 CAGR 差（pp）","2026 增长 CI (bp/日)","2026 Holm p","证据"],
        [[r.rank_2018_2025,r.field,r.experiment,fmt(r.cny_2018_2025,"+,.2f"),fmt(r.r2018_2025_pp),
          fmt(r.cagr_2018_2025_pp),r.rank_ci,fmt(r.top3_probability,".1%"),r.ci_2018_2025,
          fmt(r.p_holm_2018_2025,".4f"),r.rank_2026,fmt(r.cny_2026,"+,.2f"),fmt(r.r2026_pp),
          fmt(r.cagr_2026_pp),r.ci_2026,fmt(r.p_holm_2026,".4f"),r.tags] for r in rank.itertuples()])
    add(["字段","两期风险保护名次","两期风险保护 pp","历史正贡献年","年中位贡献 pp","最差年","历史年排名范围","最大正增益年份占比","同费用正贡献格"],
        [[r.field,f"{r.risk_rank_2018_2025}/{r.risk_rank_2026}",f"{r.mdd_2018_2025_pp:+.2f}/{r.mdd_2026_pp:+.2f}",
          f"{r.positive_years}/{r.evaluated_years}",fmt(r.year_median_pp),r.worst_year,r.annual_rank_span,
          fmt(r.max_positive_share,".1%"),f"{r.fees_positive_of_8}/8"] for r in rank.itertuples()])
    add(["阶段","字段","Five 单删 pp","Ten 单删 pp","主双删 pp","费用明细"],[[st,f,
         *[fmt(q.iloc[0].retention_pp) if len(q) else "NA" for q in
           [acct.query("stage == @st and fee == @S0 and risk == @PRIMARY and experiment == @code")
            for code in ("five_drop_"+f,"ten_drop_"+f,primary(f))]],
         "[路径/费用](risk_paths.csv)"] for st in phases for f in FIELDS])
    for fields,title,formats in [
        (["nav","net_return","cagr","volatility","sharpe","sortino","mdd","calmar","es95"],
         ["终值 元","净收益","CAGR","波动","Sharpe","Sortino","MDD 幅度","Calmar","ES95 日损失"],
         [",.2f",".2%",".2%",".2%",".3f",".3f",".2%",".3f",".2%"]),
        (["win_rate","profit_loss_ratio","trade_count","holding_sessions","turnover","cost","rejected_orders","exposure","cash_days","gross_profit","unrealized"],
         ["胜率","盈亏比","成交笔","持有交易日","换手","成本 元","拒单","平均敞口","现金日","毛损益 元","尾仓未实现 元"],
         [".2%",".3f",".0f",".2f",".2f",",.2f",".0f",".2%",".0f",",.2f",",.2f"]),
    ]:
        add(["阶段","实验","风险","费用",*[n+" E0 / 删除" for n in title]],[
             [r["stage"],r["experiment"],r["risk"],r["fee"],*[fmt(r["e0_"+f],fmat)+" / "+fmt(r[f],fmat)
               for f,fmat in zip(fields,formats,strict=True)]] for r in acct.to_dict("records")])
    display=period[period.window.eq("YEAR_CONTINUOUS") & period.risk.eq(PRIMARY)]
    add(["连续账户年度","配置","E0/删后收益","保留 pp","Top2/成交/调仓倍率/参与日变化"],[
         [r.period,r.experiment,f"{r.e0_return:+.2%} / {r.delete_return:+.2%}",fmt(r.retention_pp),
          f"{r.top2_changed_days}/{r.fill_changed_days}/{r.risk_changed_days}/{r.participation_changed_days}"]
         for r in display.itertuples()])
    month=period[period.window.eq("MONTH_CONTINUOUS")&period.risk.eq(PRIMARY)&period.experiment.isin(key)]
    add(["逐月主删减分解","阶段","正贡献月/全部","最佳月及贡献 pp","最差月及贡献 pp","完整连续和年度独立记录"],[
          [ec,st,f"{part.retention_pp.gt(0).sum()}/{len(part)}",
           f"{part.loc[part.retention_pp.idxmax(),'period']} {part.retention_pp.max():+.2f}",
           f"{part.loc[part.retention_pp.idxmin(),'period']} {part.retention_pp.min():+.2f}",
           "[逐月与连续年度](continuous_periods.csv) · [年度现金重置](verified_year_cash_reset.csv)"]
          for (ec,st),part in month.groupby(["experiment","stage"])])
    add(["风险分解","阶段","费用","D 总 pp","D 打分 pp","D 风险路径 pp"],[
         [r.experiment,r.stage,r.fee,fmt(r.d_total_pp),fmt(r.d_score_pp),fmt(r.d_risk_path_pp)]
         for r in risk[risk.experiment.isin(key)].itertuples()])
    add(["互动删减字段","阶段","费用","训练期 ρ","E0","删 i","删 j","同删","交互 pp"],[
         [r.first+" × "+r.second,r.stage,r.fee,fmt(r.training_rho,"+.3f"),fmt(r.e0_return,"+.2%"),
          fmt(r.delete_i,"+.2%"),fmt(r.delete_j,"+.2%"),fmt(r.delete_both,"+.2%"),fmt(r.interaction_pp)]
         for r in interactions.itertuples()])
    add(["相关与分组","诊断","证据"],[
      ["相关分组","2015–2017 逐日 Spearman 中位数的绝对值 ≥0.8 完全连接，无多字段组","[91 对相关](correlations.csv) · [冻结五对](groups.json)"],
      ["交互","I=V(E0)−V(删 i)−V(删 j)+V(同删)，局部同阶段路径对照","[原始四账户](interactions.csv)"],
      ["统计","共同日期抽样 10/20/40 日；CI 非金额区间；年度、费用敏感性均保留","[检验明细](paired_growth.csv)"]])
    if pred:
        shape=pd.read_csv(root/"shap.csv")
        shape["rank_in_head_year"]=shape.groupby(["year","head"]).mean_abs_shap.rank(ascending=False,method="min")
        csv(root,"shap",shape)
        effects=pd.read_csv(root/"permutation_summary.csv")
        main_effect=effects[(effects.scope.eq("both")) | (effects.scope.eq("five") & effects.field.eq("g0_amount_log"))]
        order=main_effect.groupby("field").fused_top2_change_mean.mean().sort_values(ascending=False)
        add(["置换排名","字段","融合 Top2 改变率均值","口径","全部重复"],[
          [i,field,fmt(value,".2%"),"双头同证券映射，独占字段仅 Five",
          "[NDCG / IC / RankIC / 相关 / 变动率](permutation_summary.csv)"]
          for i,(field,value) in enumerate(order.items(),1)])
        add(["原始字段","Head","预测年","IC","RankIC","ICIR","覆盖","有可靠 IC 的天数"],[
          [r.field,r.head,r.year,fmt(r.ic,"+.4f"),fmt(r.rank_ic,"+.4f"),fmt(r.icir,"+.3f"),
           fmt(r.coverage,".2%"),r.valid_ic_days] for r in raw.itertuples()])
        add(["预测解释项","语义","完整机器结果"],[
          ["SHAP","原始 XGBRanker 分数；仅逐 Head 比较，未换算为收益","[年度平均绝对 SHAP](shap.csv)"],
          ["重复置换","年度冻结模型，日内共同映射，原资格与风险输入，预测敏感度","[20 次重复](permutation_replicates.csv) · [推理核验](inference_validation.csv)"]])
    markdown="\n".join(lines).rstrip()+"\n"
    assert all(not line or line.startswith("|") and line.endswith("|") for line in markdown.splitlines())
    write_text(root/"Baseline_V1_Factor_Analysis.md",markdown)
    write_json(root/"audit_status.json",{"status":"COMPLETE" if pred else "PREDICTION_PENDING",
        "fields":14,"core_configurations":41,"core_deletions":40,"core_s0_accounts":len(core_s0),
        "total_accounts":len(acct),"account_sources":dict(counts),"joint_pairs":len(interactions)//4,
        "core_candidates":rank.loc[rank.tags.str.contains("核心候选"),"field"].to_list(),
        "round35_unchanged":True,"markdown_table_only":True})
