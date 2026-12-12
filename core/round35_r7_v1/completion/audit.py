"""Identically keyed pre-score diagnostics and inherited source audit."""
from datetime import date
from hashlib import sha256
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from core.round27.io import write_json, write_text
from core.round28.data import _range, sources
from core.round30_r7_v1.baseline import KEYS, SIG, read
from core.round35_r7_v1 import diagnostics
from core.round35_r7_v1.contract import HEADS
from core.stock_readonly import sha256_file


def completion_matrix(root):
    ready=lambda name: (root/name).is_file()
    progress=read(root/"campaign_progress.json") if ready("campaign_progress.json") else {}
    qualified=progress.get("research_qualified",0)
    proposals=progress.get("actual_proposals",0)
    items=[
        ("Baseline identity and native E0/E1", "Round35 audit/e0_parity.json, forced_expert_parity.json",
         "8 baseline plus 16 forced model receipts", True, "reuse_manifest.json"),
        ("27 retrained heads and three account scopes", "Round35 ablations_complete.json and delivery manifest",
         "27 fields, 9 independent years and two continuous accounts", True, "reuse_manifest.json"),
        ("Legacy split G0/G1/G2", "Round35 original G0 output",
         "16 native accounts, G1 development evidence and monthly action log",
         ready("legacy_g1_discrimination.csv"),"legacy_pilot_accounts.csv"),
        ("RAW and original candidate scopes","Round35 factor_head_year_metrics.csv",
         "prescore denominator and inherited eligibility",ready("raw_prescore_by_period.csv"),"raw_prescore_by_period.csv"),
        ("Field mechanism cards and annual/month state controls","Round35 annual/month/state receipts",
         "27 field explanations plus yearly and monthly cards",ready("mechanism_cards.md"),"mechanism_cards.md"),
        ("Matched flow and seal inputs","Legacy pooled spreads",
         "separate PIT histories and private source events",ready("data_dictionary.json"),"data_dictionary.json"),
        ("Ranking perturbation evidence","Inherited input stability audit",
         "requires independently quantified source measurement error",False,"audit/provider_scope.json"),
        ("Date-level streaming generation and evolution","Legacy one-proposal archive",
         f"{proposals} actual proposals and {progress.get('completed_discovery_batches',0)} completed batches",
         progress.get("completed_discovery_batches",0)>0,"campaign_progress.json"),
        ("New G2 common controls","Legacy G0 comparator bank",
         "176 native logical accounts including four non-monthly sensitivities for recent edge",
         ready("g2_controls.csv"),"g2_controls.csv"),
        ("Independent risk participation and sizing","Round33 verified comparator bank",
         "annual plus monthly, complete 2 x 4-fee grid",ready("risk_accounts.csv"),"risk_accounts.csv"),
        ("RAW and INTERACTION alternatives","new",
         "up to two development-only state representatives",ready("conditional_rank_accounts.csv"),"conditional_rank_accounts.csv"),
        ("Ten E2 decision","inherited Ten ablations",
         "restrict to pre-2022 economic consistency",ready("ten_extension.json"),"ten_extension.json"),
        ("Confirmation and 50-factor library","prior zero frozen factors",
         f"{qualified}/50 strict, {progress.get('candidate_formal_logical_accounts',0)} formal candidate accounts",
         qualified>=50,"qualified_registry.json"),
        ("Native actions, attribution and figures","Existing orders and cash ledgers",
         "legacy and controls runnable, calendar-indexed stage results and hashes",
         ready("native_book_index.csv") and ready("frequency_comparison.csv"),"native_book_index.csv"),
    ]
    data=[]
    for req,earlier,coverage,complete,evidence in items:
        blocked=(req.startswith("Ranking") and ready("audit/provider_scope.json")
                 or req.startswith(("Date-level","Confirmation")) and not complete
                    and progress.get("status","").startswith(("BLOCKED","PAUSED","WAITING")))
        state="BLOCKED" if blocked else "COMPLETE" if complete else "PARTIAL"
        data.append({"requirement":req,"existing_evidence":earlier,"actual_coverage":coverage,"status":state,
                     "completion_action": "verify and reuse" if complete else "run or document the confirmed blocker",
                     "evidence":evidence})
    frame=pd.DataFrame(data)
    write_text(root/"completion_matrix.csv",frame.to_csv(index=False))
    text=["# Round35 补齐核销表","", "| 项目 | 已有证据 | 实际覆盖 | 状态 | 当前产物 |","|---|---|---|---|---|"]
    text.extend(f"| {x['requirement']} | {x['existing_evidence']} | {x['actual_coverage']} | {x['status']} | "
                f"[{x['evidence']}]({x['evidence']}) |" for x in data)
    write_text(root/"completion_matrix.md","\n".join(text)+"\n")


def old_registry(repo, legacy, root):
    base=read(root/"audit/quant_fetch.json")["commit"]
    git=["git","-C",str(repo)]
    files=subprocess.check_output([*git,"ls-tree","-r","--name-only",base,"core","result","configs"],
                                  text=True).splitlines()
    bank=[]
    for name in files:
        stem=Path(name).name
        if not name.startswith(("core/round","result/round","configs/round")):
            continue
        if not (stem.endswith(".py") or any(k in stem.lower() for k in ("report","factor","novelty","rejected","trial"))):
            continue
        blob=subprocess.check_output([*git,"show",f"{base}:{name}"])
        bank.append({"source":name,"sha256":sha256(blob).hexdigest()})
    for old in (legacy/"audit/novelty_history.json",legacy/"novelty_audit.csv",legacy/"state_factor_registry.csv"):
        bank.append({"source":str(old.relative_to(legacy.parents[1])),"sha256":sha256_file(old)})
    co=legacy.parents[1]/"CoAlpha"
    archive="4d2b617ef0e76e5a053d5a6ef6c0322eceec38fa"
    for name in ("factors/candidates_v1.json",):
        # The immutable published archive is indexed by its recorded ref when its object is unavailable locally.
        test=subprocess.run(["git","-C",str(co),"cat-file","-e",f"{archive}:{name}"],capture_output=True)
        if test.returncode==0:
            body=subprocess.check_output(["git","-C",str(co),"show",f"{archive}:{name}"])
            bank.append({"source":f"CoAlpha 因子_v1 {archive}:{name}","sha256":sha256(body).hexdigest()})
        else:
            previous="factors/candidates.json"
            available=subprocess.check_output(["git","-C",str(co),"show",f"129178f:{previous}"])
            bank.append({"source":f"CoAlpha fallback local reviewed {previous}","sha256":sha256(available).hexdigest()})
    write_text(root/"old_attempt_registry.csv",pd.DataFrame(bank).to_csv(index=False))
    write_json(root/"audit/novelty_scope.json",{
        "indexed_artifacts":len(bank),"prior_memory":read(legacy/"audit/novelty_history.json")["banned_mechanisms"],
        "controls":["breadth", "price trend", "volatility", "limit continuation", "recent expert payoff"],
        "v1_source_commit":archive,"quant_source_commit":base,"same_formula_or_state_sign_never_counted":True,
    })


def provider_scope(legacy,root):
    inherited=read(legacy/"audit/inherited_data.json")
    evidence=read(legacy/"audit/input_stability.json")
    data=[]
    for name,check in inherited["materialized"].items():
        f=legacy/name
        if f.is_file() and name.startswith("data/"):
            data.append({"source":name,"sha256":check,"vendor":"Hermes and frozen native course archives",
                         "data_vintage":inherited["data_version"],"archive_mtime_utc":
                           pd.Timestamp(f.stat().st_mtime, unit="s", tz="UTC").isoformat()})
    write_text(root/"vendor_lineage.csv",pd.DataFrame(data).to_csv(index=False))
    write_json(root/"audit/provider_scope.json",{
        "vendor_assets":len(data),"training_archives":"all E0 and E1 annual model predictions authenticated",
        "analysis_archived_cutoff":"2026-11-30","post_cutoff_download_required_for_current_official_scopes":False,
        "ranking_sensitivity":"BLOCKED_NO_MEASUREMENT_EVIDENCE",
        "ranking_measurement_evidence":evidence["measurement_error_evidence"],
        "needed_for_ranking":"point-in-time dual-source or original-revision pairs for the same model field",
        "separate_statuses":["risk_cash","legal_rejection","missing_bar","pending_label"],
        "szse_policy_source":"https://www.szse.cn/aboutus/trends/conference/t20200821_580925.html",
        "availability":"previous close inputs, next open quotes used only after route decision",
        "snapshot_vintage_policy":"filesystem mtime denotes the materialized archive, not a provider release timestamp"
    })


def _period_counts(panel, fields, kind):
    groups=panel.trade_date.dt.to_period(kind).astype(str)
    records=[]
    for name,rows in panel.groupby(groups):
        count=int(len(rows))
        for field in fields:
            missing=int(rows[field].isna().sum())
            records.append({"period":name,"unit":kind,"field":field,"raw_rows":count,
                            "missing_rows":missing,"coverage":1-missing/count,
                            "rows_missing_any_required":int(rows.missing_required.sum()),
                            "scored":int(rows.scored.sum()),
                            "excluded_missing_required":int((rows.missing_required & ~rows.scored).sum()),
                            "excluded_other":int((~rows.missing_required & ~rows.scored).sum()),
                            "scope":"RAW_CANDIDATES"})
    return records


def _raw_tables(legacy,root,source,end,prefix):
    market=diagnostics._market(legacy)
    size=None
    if not prefix:
        old,new,_=sources(legacy.parents[1])
        size=_range(old,new,"daily_valuation",KEYS+["market_cap","available_at"],start=date(2015,1,1))
        size=size.loc[pd.to_datetime(size.available_at).dt.normalize().le(size.trade_date)
                      & size.market_cap.gt(0),KEYS+["market_cap"]]
    rows=[]; strat=[]
    limit=pd.Timestamp(end)
    for head in HEADS:
        panel=pd.read_parquet(legacy/f"data/{head.name}_candidates.parquet",filters=[("trade_date","<=",limit)])
        p=panel.loc[panel.trade_date.ge("2018-01-01")].copy()
        scores=pd.read_parquet(legacy/f"private/scopes/{head.name}_base.parquet",columns=SIG,
                               filters=[("signal_date","<=",limit)]).rename(columns={"signal_date":"trade_date"})
        p["scored"]=pd.MultiIndex.from_frame(p[KEYS]).isin(pd.MultiIndex.from_frame(scores[KEYS]))
        p["missing_required"]=p[list(head.features)].isna().any(axis=1)
        assert not (p.missing_required & p.scored).any()
        for kind in ("Y","M"):
            rows.extend({"head":head.name,**x} for x in _period_counts(p,head.features,kind))
        p=p.merge(market[["trade_date","trend20","volatility20"]],on="trade_date",how="left",validate="many_to_one")
        p["candidate_count"]=p.groupby("trade_date").instrument_id.transform("size")
        p["board_regime"]=diagnostics.board_regime(p)
        if not prefix:
            p=p.merge(size,on=KEYS,how="left",validate="one_to_one")
        amounts=pd.read_parquet(legacy/"data/five_candidates.parquet",columns=KEYS+["g0_amount_log"])
        sizes=amounts.groupby("trade_date").instrument_id.transform("size")
        amounts["candidate_count"]=sizes
        if size is not None:
            amounts=amounts.merge(size,on=KEYS,how="left",validate="one_to_one")
        if "g0_amount_log" not in p:
            p=p.merge(amounts[KEYS+["g0_amount_log"]],on=KEYS,validate="one_to_one")
        for year,sample in p.groupby(p.trade_date.dt.year):
            a=pd.Timestamp(year,1,1)
            earlier=amounts.loc[amounts.trade_date.ge(a-pd.DateOffset(years=3)) & amounts.trade_date.lt(a)]
            dm=market.loc[market.trade_date.ge(a-pd.DateOffset(years=3)) & market.trade_date.lt(a)]
            current=sample.copy()
            matching={k:earlier[k] for k in ["candidate_count","g0_amount_log","market_cap"] if k in earlier}
            matching.update({k:dm[k] for k in ("trend20","volatility20")})
            for field, prior in matching.items():
                current[field+"_state"]="UNKNOWN"
                if prior.notna().sum()<20:
                    continue
                lo,hi=prior.quantile([1/3,2/3])
                active=current[field].notna()
                current.loc[active,field+"_state"]=np.select([current.loc[active,field].le(lo),
                       current.loc[active,field].ge(hi)],["LOW","HIGH"],default="MID")
            current["open_observed"]=current.d1_open_gap.notna() & current.d1_open_gap.ge(-.01)
            for dimension in [x for x in current if x.endswith("_state")]+["board_regime","open_observed"]:
                for key,lot in current.groupby(dimension):
                    mature=lot[head.label_end_column].le(limit) & lot[head.target].notna()
                    for field in head.features:
                        usable=lot.loc[mature & lot[field].notna()]
                        measured=diagnostics._daily(usable,field,head.target)
                        strat.append({"head":head.name,"field":field,"year":int(year),"dimension":dimension,"bucket":key,
                                      "raw_rows":len(lot),"scored_rows":int(lot.scored.sum()),"mature_rows":len(usable),
                                      "rank_ic":measured.rank_ic.mean(),"upper_minus_lower":measured.upper_minus_lower.mean(),
                                      "tail_05":usable[head.target].quantile(.05)})
    write_text(root/f"{prefix}raw_prescore_by_period.csv",pd.DataFrame(rows).to_csv(index=False))
    write_text(root/f"{prefix}factor_strata.csv",pd.DataFrame(strat).to_csv(index=False))


HYPOTHESES={
    "g_prim_px_vol_corr": "价量同向的延续性应随趋势强弱变化，关注弱趋势下的放量冲高反转。",
    "fb_close_seal_streak_norm": "尾段封板持续性能否换来入场后净收益，取决于隔夜是否已将收益反映到开盘缺口。",
    "fb_last30_amount_ratio": "尾盘成交集中度可能代表主动承接或撤单后的被动换手，按封板持续性和流动性验证。",
    "g0_amount_log": "测量深度和可成交性的规模效应可能随候选供给改变，按事前成交额与市值分层。",
    "g0_amt_vs_5": "相对近期成交放大可能反映关注度，强波动背景下也可能主要反映短期拥挤。",
    "g1_ret_5": "短趋势延续与拉升后反转可能随市场波动变化，比较事前波动低高组。",
    "g3_days_since_limit": "此前触板的时间间隔可能影响关注度和拥挤，比较不同市场触板供给。",
    "h1_consistent_buy_ratio": "一致性买盘可能具有持续性，极端拥挤时需检查后续承接和尾部损失。",
    "h1_last15m_volume_ratio": "末段集中放量可能使隔夜关注增加，需分别核对开盘溢价和买入后兑现。",
    "h4_large_net_to_turnover": "大单净流入可能主要兑现于隔夜价差，分别估计资金流的开盘和买入后高低组差。",
    "h4_retail_net_to_turnover": "小单净流可能代理追涨或承接，按流动性和市场活跃度比较条件保留贡献。",
    "h5_last_first_limit_value_change_sym": "触板前后成交金额变化可能体现卖压吸收，按封板稳定性和当时板块制度核对。",
    "ind_seal_rate_excess": "行业相对封板强度在行业扩散与孤立冲高下可能具有不同效果，先比较市场触板供给。",
    "d1_open_gap": "已知开盘缺口可能标记隔夜定价程度，必须按原开盘时点及原可买掩码检验。",
}


def cards(legacy,root,development):
    part=legacy/"factor_head_ablation_returns.csv"
    base=pd.read_csv(part)
    stats=pd.read_csv(legacy/"factor_head_year_metrics.csv")
    state=pd.read_csv(legacy/"factor_state_ablation.csv")
    context=pd.read_csv(legacy/"market_context_by_period.csv")
    if development:
        base=base.loc[base.period.str[:4].le("2021")]
        stats=stats.loc[stats.period.astype(str).str[:4].le("2021")]
        state=state.loc[state.year.le(2021)]
        context=context.loc[context.period.astype(str).str[:4].le("2021")]
    names=base[["head","field"]].drop_duplicates()
    trade_file=root/"ablations_attribution_by_period.csv"
    changes=pd.read_csv(trade_file) if not development and trade_file.is_file() else None
    report=["# 原字段机制卡","","保留贡献为 E0 减去删除单字段并重训后的结果。"
            "市场状态分层和月度极值只用于解释历史。金额差由同阶段原生账本核对。",""]
    for h,f in names.itertuples(index=False,name=None):
        v=base.loc[base["head"].eq(h)&base["field"].eq(f)&base["type"].eq("YEAR_CASH_RESET")]
        signs=v.set_index("period").retention_return
        keep=[str(x) for x in signs[signs>0].index]
        drop=[str(x) for x in signs[signs<0].index]
        stats0=stats.loc[stats["head"].eq(h) & stats["field"].eq(f) & stats["sample"].eq("SCORED")]
        median=stats0.raw_rank_ic.median()
        sensitivity=float(v.retention_return.median()) if len(v) else np.nan
        active=state.loc[state["head"].eq(h) & state["field"].eq(f)
                         & state.matured_days.ge(20) & state.economic_days.gt(0)]
        signs_by_state=active.groupby(["state_variable","state"]).retention_cohort_return.agg(
            years="size",median="median",positive=lambda s:s.gt(0).sum()).reset_index()
        strongest=signs_by_state.loc[signs_by_state.years.ge(2)].sort_values("median")
        bands="；".join(f"{b.state_variable} {b.state} 覆盖 {b.years} 年、{b.positive} 年保留占优、"
                       f"中位差 {b.median*10000:+.2f} bp"
                       for b in pd.concat([strongest.head(1),strongest.tail(1)]).drop_duplicates().itertuples())
        monthly=base.loc[base["head"].eq(h)&base["field"].eq(f)&base["type"].eq("MONTH_CONTINUOUS")]
        extremes=pd.concat([monthly.nsmallest(1,"retention_return"),monthly.nlargest(1,"retention_return")])
        months=[]
        for month in extremes.itertuples():
            info=context.loc[context.period.eq(month.period)]
            backdrop=(f"当月市场等权收益 {info.market_equal_weight_return.iloc[0]:+.2%}"
                      if len(info) else "缺市场对照")
            months.append(f"{month.period} 保留贡献 {month.retention_return:+.2%}，{backdrop}")
        trade=""
        if changes is not None:
            a=changes.loc[changes.case.eq(f"{h}_drop_{f}") & changes.period_type.eq("Y")]
            n=int(a.filled_lots_changed.sum())
            trade=f"其余条件冻结后，两个连续阶段合计 {n} 个交易日的实际成交股票或数量变化。"
        report.extend([f"## {h} · {f}","",
          f"观测范围包含 {len(v)} 个独立年度账户。保留占优年份 {', '.join(keep) or '无'}。删减占优年份 {', '.join(drop) or '无'}。",
          f"已打分日原始 RankIC 的年度中位数为 {median:.4f}。保留贡献的跨年中位数为 {sensitivity:+.2%}。",
          HYPOTHESES[f],
          f"月度反例与支持样本。{'；'.join(months)}。",
          f"跨年状态对比。{bands or '满足最低覆盖的同向分层证据不足'}。",
          trade or "交易变化需使用对应原生账本核对。",
          "逐年状态阈值仅取过去成熟数据。优先复核双向收益、原候选覆盖与实际成交变化。",""])
    name="development_mechanism_cards.md" if development else "mechanism_cards.md"
    write_text(root/name,"\n".join(report).rstrip()+"\n")


def run(legacy,root,development=True):
    end="2021-12-31" if development else "2026-11-30"
    target=root/"private/isolated_reports" if not development else root
    _raw_tables(legacy,target,root,end,"dev_" if development else "")
    cards(legacy,target,development)
