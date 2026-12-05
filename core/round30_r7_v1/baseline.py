"""Authenticate the original R7 models, predictions and account."""
from dataclasses import asdict
from pathlib import Path
import json

import numpy as np
import pandas as pd
import xgboost
import zyquant

from core.local_executor import round7_fixed_sleeve_config, run_local_fixed_sleeve_backtest
from core.round27.io import write_json, write_parquet
from core.round7.blend import fuse_predictions
from core.round7.contract import MARKET_CONTEXT
from core.round7.risk import compute_daily_allocations, score_top2_days, auction_and_style
from core.round7.train import assert_seed_rank_invariance, ensemble_rank_pct
from core.round28.train import frame_digest, maturity
from core.stock_readonly import load_prepared_market, sha256_file

from .contract import (ALIASES, AUCTION_THRESHOLD, BASE, BASELINE_STRATEGY_ID, E0, HEADS,
                       ORIGINAL_HASH, REPO, SEEDS, STYLE_THRESHOLD, model_parameters)

KEYS = ["trade_date","instrument_id"]
SIG = ["signal_date","instrument_id"]
PRED = SIG+["score"]
SIGNAL_END = "2026-06-01"
RAW_END = "2026-07-24"
FROZEN_END = "2026-07-01"
YEARS = range(2018,2027)
THRESHOLDS = (STYLE_THRESHOLD, AUCTION_THRESHOLD)
MONEY_ATOL = 1e-8


def read(path):
    return json.loads(path.read_text())


def order(frame):
    return frame.sort_values(["signal_date","score","instrument_id"],ascending=[True,False,True],kind="stable").reset_index(drop=True)


def verify_hash(path, expected):
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"SHA256 differs: {path}")
    return actual


def fit_panel(head, train, year):
    d = train.loc[maturity(train,year,head.label_end_column)].dropna(subset=[*head.features,head.target])
    return d.loc[d.groupby("trade_date")["instrument_id"].transform("size").ge(2)].sort_values(KEYS).reset_index(drop=True)


def score_model(model, head, frame, features=None):
    if features is None:
        features = head.features
    estimator = xgboost.XGBRanker(n_jobs=2)
    estimator.load_model(model)
    actual = json.loads(estimator.get_booster().save_raw(raw_format="json"))["learner"]
    if (estimator.get_booster().num_boosted_rounds()!=100 or estimator.n_features_in_!=len(features)
        or actual["objective"]["name"]!="rank:ndcg" or actual["objective"]["lambdarank_param"]["ndcg_exp_gain"]!="1"):
        raise RuntimeError(f"Incorrect original ranker artifact: {model}")
    return order(frame[KEYS].rename(columns={"trade_date":"signal_date"}).assign(
        score=estimator.predict(frame[list(features)].to_numpy(dtype=np.float32))))


def fuse(five,ten,gaps):
    return fuse_predictions(five.rename(columns={"score":"score_five"}),ten.rename(columns={"score":"score_ten"}),gaps)


def scale(alpha,market,shared,*, frozen=True):
    daily = score_top2_days(alpha,None,shared_scores=shared)
    state, rules = compute_daily_allocations(daily,market,frozen_thresholds=THRESHOLDS if frozen else None)
    s = apply_state(alpha,state)
    return s,state,rules


def apply_state(alpha,state):
    active = state.loc[state["allocation_multiplier"].gt(0),["signal_date","allocation_multiplier"]]
    return alpha.merge(active,on="signal_date",validate="many_to_one")


def assert_scores(a,b):
    pd.testing.assert_frame_equal(order(a),order(b),check_exact=True)


def ledgers(result, archived):
    reports = {}
    for name in ("nav","trades","costs","positions","cashflows","sleeve_states","rejections"):
        expected = pd.read_parquet(archived/f"{name}.parquet")
        actual = result[name]
        missing = set(expected.columns).difference(actual.columns)
        if missing:
            raise AssertionError(f"Missing archive columns {name}: {missing}")
        # Full mutation-sensitive archive columns in original event order.
        if len(actual)!=len(expected):
            raise AssertionError(f"Archive ledger row count differs: {name}")
        if len(expected.columns):
            pd.testing.assert_frame_equal(actual[expected.columns].reset_index(drop=True),expected.reset_index(drop=True),
                                          check_dtype=False,check_exact=False,atol=MONEY_ATOL,rtol=0)
        num = expected.select_dtypes(include="number").columns
        maximum=max((float((pd.to_numeric(actual[c],errors="coerce")-pd.to_numeric(expected[c],errors="coerce")).abs().max())
                      for c in num if expected[c].notna().any()),default=0.0)
        reports[name] = {"rows":len(expected),"sha256":sha256_file(archived/f"{name}.parquet"),
                         "columns_verified":len(expected.columns),
                         "max_numeric_abs":maximum}
    return reports


def gates_ab(project,root,*,resume):
    marker = root/"baseline_identity.json"
    audit = root/"audit/original_window_parity.json"
    if resume and marker.exists() and audit.exists():
        identity=read(marker)
        if all((project/p).is_file() and sha256_file(project/p)==h for p,h in identity["bound_source_hashes"].items()):
            return identity
    r7 = project/"result/round7"
    frozen = read(r7/"contract.json")
    if frozen["candidate"]!=BASELINE_STRATEGY_ID:
        raise AssertionError("R7 identity does not match lock")
    from core.round27.strategy import PORTFOLIO
    if {k:v for k,v,_ in PORTFOLIO[:5]} != {k:v for k,v in ALIASES.items() if k!="r7_v1"}:
        raise AssertionError("Round27 mapping differs from the user's registry")
    g = r7/"predictions/clean_risk"
    f = r7/"predictions/dual90_10_gap_floor"
    rr = read(g/"report.json")
    if tuple(rr["rules"][k] for k in ("style_low_threshold","auction_high_threshold"))!=THRESHOLDS:
        raise AssertionError("Frozen risk thresholds differ from the original")
    verify_hash(g/"predictions.parquet",ORIGINAL_HASH)
    verify_hash(g/"daily_state.parquet",rr["daily_state_sha256"])
    verify_hash(f/"predictions.parquet",rr["source_sha256"])
    verify_hash(MARKET_CONTEXT,rr["market_context_sha256"])
    verify_hash(HEADS["ten"].panel_dir/"candidate_panel.parquet",rr["candidate_panel_sha256"])
    head_frames, inventory, inputs = {},[],{}
    bound = {str(x.relative_to(project)):sha256_file(x) for x in
             [g/"predictions.parquet",g/"daily_state.parquet",g/"report.json",f/"predictions.parquet",f/"report.json",r7/"contract.json"]}
    for name,head in HEADS.items():
        top=r7/"models"/name
        erep=read(top/"ensemble_report.json")
        files=[head.panel_dir/f"{s}_panel.parquet" for s in ("training","candidate")]
        verify_hash(head.panel_dir/"manifest.json",erep["panel_manifest_sha256"])
        inputs[name]={s:sha256_file(x) for s,x in zip(("training","candidate"),files,strict=True)}
        inputs[name]["manifest"]=erep["panel_manifest_sha256"]
        fields=KEYS+list(head.features)+[head.target,head.label_end_column]
        train,test=(pd.read_parquet(x,columns=fields).replace([np.inf,-np.inf],np.nan) for x in files)
        test=test.dropna(subset=list(head.features))
        trials=[]
        for seed in SEEDS:
            suite=top/f"seed{seed}"
            tr=read(suite/"training_report.json")
            p=verify_hash(suite/"predictions.parquet",tr["prediction_sha256"])
            if not any(s["seed"]==seed and s["prediction_sha256"]==p for s in erep["seed_reports"]):
                raise AssertionError("archived seed prediction differs from head report")
            contract={**model_parameters(seed),"eval_metric":head.eval_metric,"rank_n_bins":head.rank_n_bins}
            if not (tr["features"]==list(head.features) and tr["target"]==head.target and tr["label_end_column"]==head.label_end_column
                    and all(tr["ranker"][k]==v for k,v in contract.items())):
                raise AssertionError(f"archived {name} seed {seed} configuration mismatch")
            actual=pd.read_parquet(suite/"predictions.parquet",columns=PRED)
            annual=[]
            for fold,year in zip(tr["folds"],YEARS,strict=True):
                if (fold["predict_year"],fold["train_years"])!=(year,[year-3,year-1]):
                    raise AssertionError("Archived model window differs")
                fit=fit_panel(head,train,year)
                fc=test.loc[test["trade_date"].dt.year.eq(year)]
                if len(fit)!=fold["train_rows"] or len(fc)!=fold["candidate_rows_scored"]:
                    raise AssertionError(f"Archive mask differs {name}/{year}")
                model=suite/f"models/xgbranker_{year-3}_{year-1}_to_{year}.json"
                scored=score_model(model,head,fc)
                annual.append(scored)
                sha=sha256_file(model)
                bound[str(model.relative_to(project))]=sha
                inventory.append({"head":name,"seed":seed,"year":year,"model":str(model.relative_to(project)),
                                  "model_sha256":sha,"prediction_source_sha256":p,"fit_rows":len(fit),
                                  "fit_values_sha256":frame_digest(fit[KEYS+[head.target,head.label_end_column]+list(head.features)]),
                                  "fit_keys_sha256":frame_digest(fit[KEYS]),"forecast_rows":len(fc),
                                  "forecast_values_sha256":frame_digest(fc[KEYS+list(head.features)].sort_values(KEYS)),
                                  "latest_label":str(fit[head.label_end_column].max().date())})
            assert_scores(pd.concat(annual),actual)
            trials.append(actual)
            for x in (suite/"predictions.parquet",suite/"training_report.json"):
                bound[str(x.relative_to(project))]=sha256_file(x)
        assert_seed_rank_invariance(trials)
        archived=top/"predictions.parquet"
        verify_hash(archived,erep["prediction_sha256"])
        final=ensemble_rank_pct(trials).query("signal_date <= @SIGNAL_END")
        assert_scores(final,pd.read_parquet(archived,columns=PRED))
        head_frames[name]=final
        for x in (archived,top/"ensemble_report.json"):
            bound[str(x.relative_to(project))]=sha256_file(x)
    risk_raw=pd.read_parquet(HEADS["ten"].panel_dir/"candidate_panel.parquet",
                             columns=KEYS+["d1_open_gap","label_reject_reason"]).rename(columns={"trade_date":"signal_date"})
    alpha=fuse(head_frames["five"],head_frames["ten"],risk_raw[SIG+["d1_open_gap"]])
    assert_scores(alpha,pd.read_parquet(f/"predictions.parquet"))
    market=pd.read_parquet(MARKET_CONTEXT)
    scores,state,rules=scale(alpha,market,auction_and_style(risk_raw))
    pd.testing.assert_frame_equal(scores,pd.read_parquet(g/"predictions.parquet"),check_exact=True)
    pd.testing.assert_frame_equal(state,pd.read_parquet(g/"daily_state.parquet"),check_exact=True)
    cfg=round7_fixed_sleeve_config()
    target=r7/BASELINE_STRATEGY_ID
    old=read(target/"report.json")
    if read_config(cfg)!=old["config"] or old["predictions_sha256"]!=ORIGINAL_HASH:
        raise AssertionError("Original execution configuration mismatch")
    legacy=load_prepared_market(warmup_ma5=True)
    if legacy["snapshot_fingerprint"]!=old["snapshot_fingerprint"]:
        raise AssertionError("Original market snapshot identity differs")
    result=run_local_fixed_sleeve_backtest(scores,legacy["prepared"],config=cfg,start_date="2018-01-01",end_date=RAW_END)
    books=ledgers(result,target)
    m=result["report"]["metrics"]
    if len(result["trades"])!=2158 or abs(m["final_asset"]-8093822.742344557)>MONEY_ATOL or abs(m["max_drawdown"]+.25415996098636673)>1e-14:
        raise AssertionError("Original account fingerprint differs")
    pd.DataFrame(inventory).to_csv(root/"audit/original_models.csv",index=False)
    bound.update({str((target/f"{b}.parquet").relative_to(project)):r["sha256"] for b,r in books.items()})
    identity={"status":"VERIFIED","baseline_strategy_id":BASELINE_STRATEGY_ID,"baseline_experiment_id":E0,"aliases":ALIASES,
              "design_commit":BASE,"original_models":len(inventory),"original_inputs":inputs,"model_parameters":model_parameters(SEEDS[0]),
              "heads":{name:head.to_dict() for name,head in HEADS.items()},"engine":read_config(cfg),
              "environment":{"xgboost":xgboost.__version__,"zyquant":zyquant.__version__,"pandas":pd.__version__},
              "frozen_risk":rules,"clean_risk_archive_sha256":ORIGINAL_HASH,"bound_source_hashes":bound}
    write_json(audit,{"status":"PASS","signal_end":SIGNAL_END,"seed_end":FROZEN_END,"market_end":RAW_END,
                      "pre_gap_common_rows":len(head_frames["five"]),"gap_rows":len(alpha),"risk_rows":len(scores),
                      "exact_head_scores_gap_ranks_blend_and_risk":True,"money_atol":MONEY_ATOL,"relative_tolerance":0,
                      "trades":len(result["trades"]),"final_asset":m["final_asset"],"max_drawdown":m["max_drawdown"],"ledgers":books})
    write_json(marker,identity)
    print("Gate A/B passed",len(inventory),m["final_asset"],flush=True)
    return identity


def read_config(cfg):
    return json.loads(json.dumps(asdict(cfg)))


def legacy_27(project,root,prepared):
    from first_board_hermes.fixed_sleeve_backtest import prepare_fixed_sleeve_market
    from core.round27.replay import _window_bars, _run
    from core.round27.strategy import score_heads
    from datetime import date

    reference=project/"result/round27/2026-01-01_2026-11-30"
    archived=reference/"strategies"/BASELINE_STRATEGY_ID
    m=read(reference/"run_manifest.json")
    for h in m["files"]:
        if h["path"].startswith(f"strategies/{BASELINE_STRATEGY_ID}/"):
            verify_hash(reference/h["path"],h["sha256"])
    cand=pd.read_parquet(prepared/"candidates.parquet").rename(columns={"trade_date":"signal_date"})
    risk=pd.read_parquet(HEADS["ten"].panel_dir/"candidate_panel.parquet",
                         columns=KEYS+["d1_open_gap","label_reject_reason"]).rename(columns={"trade_date":"signal_date"})
    models=project/"result/round7/models"
    five,ten=score_heads(cand,models)
    prior=pd.read_parquet(project/"result/round7/predictions/dual90_10_gap_floor/predictions.parquet")
    alpha=pd.concat([prior,fuse(five,ten,cand[SIG+["d1_open_gap"]])],ignore_index=True)
    rp=pd.concat([risk.query("signal_date <= @SIGNAL_END"),cand[risk.columns]],ignore_index=True)
    result,state,_=scale(alpha,pd.read_parquet(prepared/"context.parquet"),auction_and_style(rp),frozen=False)
    result=result.query("'2026-01-01' <= signal_date <= '2026-11-30'")
    pd.testing.assert_frame_equal(result.reset_index(drop=True),pd.read_parquet(archived/"signals.parquet"),check_exact=True)
    market=prepare_fixed_sleeve_market(_window_bars(prepared,date(2026,1,1)))
    output=_run(result,market,date(2026,1,1),date(2026,11,30))
    proof=ledgers(output,archived)
    write_json(root/"audit/round27_snapshot_reproduction.json",{"status":"PASS","ledger":proof,
               "input_version":m["inputs_sha256"],"legacy_calibration_audit_only":True,"score_rows":len(result),
               "reference_asset":output["report"]["metrics"]["final_asset"]})
