"""Stage the original R7 panels and verified forward inputs on one exchange clock."""
from datetime import date, datetime, timezone
from pathlib import Path
import json

import numpy as np
import pandas as pd

from core.round27.io import write_json, write_parquet
from core.round28.data import calendar, dated, gap_panel, sources, table
from core.round28.train import fill_diagnostic_labels
from core.round30.contract import DIRECTIONS, FORMULAS
from core.round30.factors import noise
from core.stock_readonly import sha256_file

from .baseline import KEYS, SIG, read, verify_hash
from .contract import (ALIASES, ALPHA, ATTRIBUTION_CONTROL, AUCTION_THRESHOLD, BASE, BASELINE_STRATEGY_ID, BOOT, BRIDGE,
      COSTS, E0, ECONOMIC, FEATURES, FROZEN_GATES, GAP_FLOOR, HEADS, MATRIX, NOISES, NOISE_COLUMN, REPO, SEEDS, STAGES,
      STYLE_THRESHOLD, TEN_WEIGHT, digest)

FIELDS = ["open","pre_close","limit_up","paused"]


def stage_factors(project,root,keys):
    orig=project/"result/round30"
    tracked=REPO/"result/round30/audit/factors.json"
    verify_hash(orig/"audit/factors.json",sha256_file(tracked))
    f=orig/"factors/factors.parquet"
    verify_hash(f,read(tracked)["sha256"])
    cols=KEYS+[*FEATURES.values(),NOISE_COLUMN,"n1_status","n2_status","n3_status"]
    bank=pd.read_parquet(f,columns=cols)
    covered=keys.merge(bank,on=KEYS,how="left",indicator=True,validate="one_to_one")
    missing=covered.loc[covered["_merge"].eq("left_only"),KEYS]
    recovery={}
    if len(missing):
        from core.round30 import daily,minutes
        from core.round30.factors import migrate
        pocket=root/"private"/"factor_recovery"
        for part in ("audit","data","private"):
            (pocket/part).mkdir(parents=True,exist_ok=True)
        market=pocket/"data/market.parquet"
        if not market.exists():
            market.symlink_to(root/"data/market.parquet")
        mg,counts=migrate(project,root,missing)
        daily.materialize(project,pocket,missing)
        minutes.materialize(project,pocket,missing,8)
        recent=mg.merge(pd.read_parquet(pocket/"private/daily_factors.parquet"),on=KEYS,validate="one_to_one")
        recent=recent.merge(pd.read_parquet(pocket/"private/minute_factors.parquet"),on=KEYS,validate="one_to_one")
        recent[NOISE_COLUMN]=[noise(day,stock) for day,stock in recent[KEYS].itertuples(index=False,name=None)]
        recovery={"migrated":counts,"minute":read(pocket/"audit/minute_factor_inputs.json")}
        covered=pd.concat([covered.loc[covered["_merge"].eq("both"),cols],recent[cols]],ignore_index=True)
    else:
        covered=covered[cols]
    if len(covered)!=len(keys) or covered.duplicated(KEYS).any():
        raise AssertionError("Factor cache narrowed the original R7 universe")
    check=np.array([noise(day,stock) for day,stock in covered[KEYS].itertuples(index=False,name=None)])
    np.testing.assert_array_equal(covered[NOISE_COLUMN],check)
    path=root/"factors/factor_panel.parquet"
    write_parquet(path,covered)
    return {"key_rows":len(keys),"keys_recomputed":len(missing),"cache_sha256":sha256_file(f),"sha256":sha256_file(path),
            "nonmissing":{f:int(covered[f].notna().sum()) for f in FEATURES.values()},"recovery":recovery,
            "minute_cache_validation":read(orig/"audit/minute_factor_inputs.json"),
            "new_factor_missing_reasons":{f:covered[f].value_counts().to_dict() for f in ("n1_status","n2_status","n3_status")}}


def open_quotes(keys,bars,days):
    index=days.get_indexer(keys["trade_date"])
    if (index<0).any():
        raise AssertionError("Off-calendar candidate keys")
    dates=np.full(len(keys),np.datetime64("NaT"),dtype="datetime64[ns]")
    has=index+1<len(days)
    dates[has]=days[index[has]+1].to_numpy()
    frame=keys.assign(entry_date=dates)
    frame=frame.merge(bars[KEYS+FIELDS].rename(columns={"trade_date":"entry_date"}),on=["entry_date","instrument_id"],
                      how="left",validate="many_to_one")
    has_open=frame["open"].gt(0)&frame["pre_close"].gt(0)&frame["paused"].eq(False)
    hit=frame["limit_up"].gt(0)&frame["open"].ge(frame["limit_up"]-1e-4)
    frame["known_gap"]=(frame["open"]/frame["pre_close"]-1).where(has_open)
    frame["open_reason"]=np.select([frame["entry_date"].isna(),~has_open,hit],
                                   ["D1_OUTSIDE_AVAILABLE_WINDOW","missing_buy_open","buy_open_limit_up"],default="ok")
    return frame[KEYS+["entry_date","open","pre_close","known_gap","open_reason"]]


def coverage(frame,fields):
    return {f:int(frame[f].notna().sum()) for f in fields}


def prepare(project,root,identity):
    old,new,prepared=sources(project)
    manifest=read(prepared/"manifest.json")
    for row in manifest["files"]:
        verify_hash(prepared/row["path"],row["sha256"])
    prior=root/"audit/data_sources.json"
    if prior.exists() and (root/"audit/preregistration.json").exists():
        p=read(prior)
        if all((root/f).is_file() and sha256_file(root/f)==h for f,h in p["materialized"].items()):
            return p
    bridge=project/"result/round28_1/audit/bridge.json"
    verify_hash(bridge,sha256_file(REPO/"result/round28_1/audit/bridge.json"))
    from core.round28_1.bridge import OLD_MINUTE
    for row in read(bridge)["minute_partitions"]:
        verify_hash(OLD_MINUTE/f"trade_date={row['date']}"/"part.parquet",row["sha256"])
    data=root/"data"
    official=project/"result/round28/data/market.parquet"
    market=data/"market.parquet"
    verify_hash(official,read(REPO/"result/round28_1/audit/round28_reuse.json")["market_sha256"])
    if not market.exists():
        market.symlink_to(official)
    verify_hash(market,sha256_file(official))
    days=calendar(old,new)
    bars=pd.read_parquet(market,columns=KEYS+FIELDS)
    if len(days[days>=bars["trade_date"].min()].difference(pd.DatetimeIndex(bars["trade_date"].unique()))):
        raise AssertionError("Full market day absent")
    prior_bars=dated(table(old,"daily_raw",start=days[0].date(),end=(bars["trade_date"].min()-pd.Timedelta(days=1)).date(),
                           fields=KEYS+FIELDS))
    full=pd.concat([prior_bars,bars],ignore_index=True)
    del bars,prior_bars
    forward=pd.read_parquet(prepared/"candidates.parquet").query("trade_date >= @BRIDGE").copy()
    base_features=list(HEADS["five"].features)
    non_gap=[f for f in base_features if f!="d1_open_gap"]
    if forward[non_gap].isna().all().any():
        raise RuntimeError("Extension has a completely missing R7 feature")
    if forward["h5_last_first_limit_value_change_sym"].isna().any():
        raise RuntimeError("Missing R7 first/last seal inputs must be checked at source before using the extension")
    years=[]
    panels={}
    risk_fields=KEYS+["d1_open_gap","label_reject_reason"]
    for name, head in HEADS.items():
        fields=KEYS+list(head.features)+[head.target,head.label_end_column]
        sources_paths={k:head.panel_dir/f"{k}_panel.parquet" for k in ("training","candidate")}
        for part,path in sources_paths.items():
            verify_hash(path,identity["original_inputs"][name][part])
        tr=pd.read_parquet(sources_paths["training"],columns=fields)
        old_candidates=pd.read_parquet(sources_paths["candidate"],columns=fields+["label_reject_reason"])
        years.extend((tr[KEYS],old_candidates[KEYS]))
        trainfile=data/f"{name}_train.parquet"
        write_parquet(trainfile,tr)
        panels[name]=old_candidates
    pd.testing.assert_frame_equal(panels["five"][KEYS],panels["ten"][KEYS],check_exact=True)
    old_risk=panels["ten"][risk_fields]
    combined=pd.concat([old_risk,forward[risk_fields]],ignore_index=True)
    quotes=open_quotes(combined[KEYS],full,days)
    release_gap=gap_panel(combined[KEYS],full,days).rename(columns={"open_gap":"known_gap"})
    pd.testing.assert_frame_equal(quotes[KEYS+["known_gap"]],release_gap,check_exact=True)
    del full
    merged=combined.merge(quotes,on=KEYS,validate="one_to_one")
    reasons={"missing_buy_open","buy_open_limit_up"}
    merged["old_block"]=merged["label_reject_reason"].isin(reasons)
    merged["causal_block"]=merged["open_reason"].isin(reasons)
    merged["risk_block_difference"]=merged["old_block"].ne(merged["causal_block"])
    merged["gap_difference"]=~np.isclose(merged["known_gap"],merged["d1_open_gap"],atol=1e-10,rtol=0,equal_nan=True)
    counts=merged.assign(year=merged["trade_date"].dt.year).groupby("year")[["risk_block_difference","gap_difference"]].sum()
    counts.to_csv(root/"audit/open_only_comparison.csv")
    forward=forward.drop(columns="d1_open_gap").merge(quotes[KEYS+["known_gap"]],on=KEYS,how="left",validate="one_to_one")
    forward=forward.rename(columns={"known_gap":"d1_open_gap"})
    out_labels,label_audit=fill_diagnostic_labels(forward,root)
    for name,head in HEADS.items():
        new_rows=forward[KEYS+list(head.features)].merge(out_labels,on=KEYS,validate="one_to_one")
        include=panels[name].columns
        frame=pd.concat([panels[name],new_rows[include]],ignore_index=True).sort_values(KEYS)
        write_parquet(data/f"{name}_candidates.parquet",frame)
    # Full pre-gap universe. Its status is defined at D+1 open, independent of D+1 volume and any exit information.
    write_parquet(data/"risk_panel.parquet",merged[KEYS+["known_gap","open_reason"]].rename(columns={
         "trade_date":"signal_date","known_gap":"d1_open_gap","open_reason":"label_reject_reason"}))
    write_parquet(data/"opening_quotes.parquet",quotes)
    keys=pd.concat([*years,forward[KEYS]],ignore_index=True).drop_duplicates().query('trade_date >= "2015-01-01"').sort_values(KEYS)
    factors=stage_factors(project,root,keys)
    ctx=data/"context.parquet"
    if not ctx.exists():
        ctx.symlink_to(prepared/"context.parquet")
    materialized={str(p.relative_to(root)):sha256_file(p) for p in
                   [*data.glob("*.parquet"),root/"factors/factor_panel.parquet"]}
    scope=merged["trade_date"].ge(BRIDGE)
    payload={"status":"VERIFIED","data_version":digest(materialized),"materialized":materialized,
             "first_true_extension":BRIDGE,"extension_candidates":len(forward),"bridge_candidates":read(bridge)["same_candidates"],
             "archive_snapshot_fingerprint":old.metadata.fingerprint,"extension_snapshot_fingerprint":new.metadata.fingerprint,
             "prepared_manifest_sha256":sha256_file(prepared/"manifest.json"),"bridge_sha256":sha256_file(bridge),
             "market_dates":[str(days[0].date()),str(days[-1].date())],"units":"OHLC CNY/share; amount and float/total cap CNY; volume shares; gaps and returns decimals",
             "extension_feature_nonmissing":coverage(forward,base_features),
             "r7_july24_first_last_seal":{"rows":int(forward["trade_date"].eq("2026-07-24").sum()),
                                        "nonmissing":int(forward.loc[forward["trade_date"].eq("2026-07-24"),"h5_last_first_limit_value_change_sym"].notna().sum())},
             "opening_decision":"D+1 open/pre_close at open, no D+1 volume; old auction blockers independently reconstructed",
             "release_gap_differences":int(merged.loc[scope,"gap_difference"].sum()),
             "opening_blocker_differences_all_years":int(merged["risk_block_difference"].sum()),
             "opening_unavailable_counts":merged.loc[scope,"open_reason"].value_counts().to_dict(),
             "removed_beyond_cutoff_next_open":int(quotes["entry_date"].isna().sum()),"diagnostic_labels":label_audit,
             "factor_inputs":factors,"new_downloads":factors["recovery"].get("minute",{}).get("recovery",{}).get("download_files",0),
             "tables":{"seals":"Hermes daily_limit_events first_limit_value and last_limit_value, symmetric change",
                       "money":"Hermes daily_money_flow net_inflow_l, retail_net_inflow and turnover_value",
                       "stock":"Hermes mkt_equd, market rules, SW PIT industry, PCV, BCVP_15MIN; AmazingData minute bars"},
             "verified_utc":datetime.now(timezone.utc).isoformat()}
    write_json(prior,payload)
    return payload


def freeze(root, data, identity):
    formula_paths=("core/round28/contract.py","core/round28/factors.py","core/round29/contract.py","core/round29/factors.py",
                   "core/round30/contract.py","core/round30/daily.py","core/round30/minutes.py","core/round30/factors.py")
    spec={"baseline_strategy_id":BASELINE_STRATEGY_ID,"baseline_experiment_id":E0,"base_commit":BASE,
          "portfolio_aliases":ALIASES,"matrix":MATRIX,"factors":FEATURES,"directions":DIRECTIONS,"fixed_new_definitions":FORMULAS,
          "formula_source_sha256":{p:sha256_file(REPO/p) for p in formula_paths},"data_version":data["data_version"],
          "heads":identity["heads"],"parameters":identity["model_parameters"],"seeds":SEEDS,
          "fit":"Y−3..Y−1 matured before Y, original masks only, native optional NaN",
          "risk":{"style_low_threshold":STYLE_THRESHOLD,"auction_high_threshold":AUCTION_THRESHOLD,"breadth_min":.45,
                  "style_top2_weights":[.75,.25],"rule_source":"core/round7/risk.py","retains_warmup":True},
          "open":{"floor":GAP_FLOOR,"source":"D+1 open / D+1 pre_close −1, no D+1 volume","ten_weight":TEN_WEIGHT},
          "execution":identity["engine"],"stages":STAGES,"fees":COSTS,"economic_gate":FROZEN_GATES,
          "statistics":{**BOOT,"family":list(ECONOMIC),"noise_excluded":list(NOISES),"single_sided_alpha":ALPHA,
                        "adoption":"both economic gates AND positive two-sided 95% paired daily-return interval AND one-sided Holm and family SPA consistent p <= .05 for each phase"},
          "diagnostics":{"risk_counterfactual":"both economic gates, substitute E0 daily multiplier before portfolio filtering; portfolio keeps own NAV",
                         "conditional_controls":ATTRIBUTION_CONTROL,"return_legs":["D close to D1 raw open","D1 open to executed exit","net realized or marked"]},
          "report_roles":{"2026":"previously reviewed extension","production_changed":False,"auto_promote":False}}
    spec["sha256"]=digest(spec)
    file=root/"audit/preregistration.json"
    if file.exists() and read(file)!=json.loads(json.dumps(spec)):
        raise AssertionError("Frozen Round30 corrected registration differs")
    if not file.exists():
        write_json(file,spec)
    pd.DataFrame([{"experiment_id":e,"five_variant":f,"ten_variant":t,"role":"baseline" if e==E0 else "noise" if e in NOISES else "economic",
                   "baseline_strategy_id":BASELINE_STRATEGY_ID,"baseline_experiment_id":E0}
                   for e,(f,t) in MATRIX.items()]).to_csv(root/"experiment_matrix.csv",index=False)
    return spec
