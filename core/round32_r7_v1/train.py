"""Train Ten-only state controls and numerical additions, with separately verified model and score caches."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from first_board_hermes import baseline as native

from core.round27.io import write_json,write_parquet
from core.round28.train import frame_digest
from core.round30_r7_v1.baseline import KEYS,PRED,SIG,YEARS,fit_panel,order,read,score_model
from core.round30_r7_v1.models import matches_report,params
from core.round7.contract import TEN_HEAD
from core.round7.train import assert_seed_rank_invariance,ensemble_rank_pct
from core.stock_readonly import sha256_file

from .contract import FIELDS,STATES,REPO,SEEDS,digest


def _year(task):
    root,year,code,extra,fit,forecast,resume=task
    h=TEN_HEAD
    names=[*h.features,*extra]
    used=KEYS+[h.target,h.label_end_column]+names
    fit_hash=frame_digest(fit[used])
    pred_hash=frame_digest(forecast[KEYS+names])
    factory=sha256_file(Path(native.__file__))
    pred_tables,rows=[],[]
    for seed in SEEDS:
        d=root/"private/ten_models"/code/str(year)/str(seed)
        model=d/"models"/f"xgbranker_{year-3}_{year-1}_to_{year}.json"
        mf=d/"model_cache.json"
        pf=d/"prediction_cache.json"
        store=d/"predictions.parquet"
        fit_id=digest([fit_hash,params(h,seed),h.target,h.label_end_column,names,factory])
        memo=read(mf) if resume and mf.exists() else {}
        fit_valid=model.exists() and memo.get("fit_id")==fit_id and memo.get("sha256")==sha256_file(model)
        pred=read(pf) if resume and pf.exists() else {}
        model_action="TRAINED"
        pred_action="PREDICTED"
        if fit_valid:
            model_action="REUSED"
            if pred.get("pred_input")==pred_hash and pred.get("model_sha256")==memo["sha256"] and store.exists() and pred.get("file_sha256")==sha256_file(store):
                scores=pd.read_parquet(store)
                pred_action="REUSED"
            else:
                scores=score_model(model,h,forecast,names)
                write_parquet(store,scores)
        else:
            scores,report=native.rolling_train_predict(fit,forecast,d,features=names,config=native.RankerConfig(**params(h,seed)),
                    target=h.target,label_end_column=h.label_end_column,first_prediction_year=year,last_prediction_year=year,
                    required_features=h.features,native_nan_features=extra)
            if not matches_report(report,h,names,seed,year,len(fit)):
                raise AssertionError("Ten inherited training mask or identity changed")
            scores=scores[PRED]
            write_parquet(store,scores)
        model_sha=sha256_file(model)
        keys=scores[SIG].rename(columns={"signal_date":"trade_date"}).sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(keys,forecast[KEYS],check_exact=True)
        write_json(mf,{"fit_id":fit_id,"sha256":model_sha,"fit_input":fit_hash})
        write_json(pf,{"pred_input":pred_hash,"model_sha256":model_sha,"file_sha256":sha256_file(store)})
        rows.append({"experiment":code,"head":"ten","year":year,"seed":seed,"model_action":model_action,"forecast_action":pred_action,
            "model_path":str(model.relative_to(root)),"model_sha256":model_sha,"forecast_file_sha256":sha256_file(store),
            "fit_value_sha256":fit_hash,"forecast_value_sha256":pred_hash,
            "fit_keys":frame_digest(fit[KEYS]),"forecast_keys":frame_digest(forecast[KEYS]),"fit_rows":len(fit),
            "forecast_rows":len(forecast),"fit_extra_finite":";".join(str(fit[k].notna().sum()) for k in extra),"forecast_extra_finite":";".join(str(forecast[k].notna().sum()) for k in extra),
            "label_maturity":str(fit[h.label_end_column].max().date()),"feature_order":";".join(names)})
        pred_tables.append(scores)
    assert_seed_rank_invariance(pred_tables)
    paths=len({frame_digest(order(d)) for d in pred_tables})
    for r in rows:
        r["exact_score_paths"]=paths
        r["rank_invariance"]=True
    return ensemble_rank_pct(pred_tables),rows


def train(root,code,fid,mode,workers,resume):
    extra = [*STATES[fid], *([FIELDS[fid]] if mode=="numeric" else [])]
    data=root/"factors"/f"{fid}.parquet"
    sha=sha256_file(data)
    meta=root/"audit"/f"fit_{code}.json"
    predictions=root/"private/scopes"/f"ten_{code}.parquet"
    if resume and meta.exists() and predictions.exists():
        old=read(meta)
        if old["factor_sha256"]==sha and old["scope_sha256"]==sha256_file(predictions):
            stack=pd.read_csv(root/"audit"/f"fit_rows_{code}.csv")
            if all((root/x.model_path).is_file() and sha256_file(root/x.model_path)==x.model_sha256 for x in stack.itertuples(index=False) if x.model_action!="NO_IDENTIFIABLE_INPUT"):
                return
    h=TEN_HEAD
    x=pd.read_parquet(data,columns=KEYS+extra)
    t,c=[pd.read_parquet(root/f"data/ten_{kind}.parquet").replace([np.inf,-np.inf],np.nan).merge(
        x,on=KEYS,how="left",validate="one_to_one") for kind in ("train","candidates")]
    c=c.dropna(subset=list(h.features)).sort_values(KEYS)
    proof=pd.read_csv(REPO/"result/round30_r7_v1/audit/matched_masks.csv").query("head=='ten' and variant=='base'").set_index("year")
    jobs=[]
    records=[]
    out=[]
    base = pd.read_parquet(root/"private/scopes/ten_base.parquet")
    for y in YEARS:
        f=fit_panel(h,t,y)
        p=c.loc[c.trade_date.dt.year.eq(y)].reset_index(drop=True)
        assert len(f)==proof.loc[y,"training_rows"] and len(p)==proof.loc[y,"prediction_rows"]
        assert frame_digest(f[KEYS])==proof.loc[y,"fit_mask_sha256"] and frame_digest(p[KEYS])==proof.loc[y,"forecast_mask_sha256"]
        assert f[h.label_end_column].max()<pd.Timestamp(y,1,1)
        cols=KEYS+[h.target,h.label_end_column]+list(h.features)+extra
        if not extra or (mode=="numeric" and f[FIELDS[fid]].nunique()<2) or all(f[k].nunique(dropna=False)<=1 for k in extra):
            out.append(base.loc[base.signal_date.dt.year.eq(y)])
            records.append({"experiment":code,"head":"ten","year":y,"model_action":"NO_IDENTIFIABLE_INPUT",
                 "forecast_action":"BASELINE_REFERENCE_ONLY","model_sha256":None,
                 "baseline_reference_scope_sha256":sha256_file(root/"private/scopes/ten_base.parquet"),
                 "fit_rows":len(f),"forecast_rows":len(p),"fit_keys":frame_digest(f[KEYS]),"forecast_keys":frame_digest(p[KEYS]),
                 "label_maturity":str(f[h.label_end_column].max().date()),"feature_order":";".join([*h.features,*extra]),
                 "rank_invariance":True,"exact_score_paths":1})
        else:
            jobs.append((root,y,code,extra,f[cols],p[cols],resume))
    if not jobs and mode=="numeric":
        raise RuntimeError("No year has an identifiable numerical input")
    if jobs:
        with ProcessPoolExecutor(max_workers=min(workers,len(jobs)),mp_context=get_context("spawn")) as pool:
            for scope,result in pool.map(_year,jobs):
                out.append(scope)
                records.extend(result)
    write_parquet(predictions,order(pd.concat(out,ignore_index=True)))
    pd.DataFrame(records).to_csv(root/"audit"/f"fit_rows_{code}.csv",index=False)
    write_json(meta,{"status":"COMPLETE","factor_sha256":sha,"scope_sha256":sha256_file(predictions),
                     "model_identity":digest([r["model_sha256"] or r["baseline_reference_scope_sha256"] for r in records]),"model_references":sum(r["model_action"]!="NO_IDENTIFIABLE_INPUT" for r in records),
                     "skipped_years":[r["year"] for r in records if r["model_action"]=="NO_IDENTIFIABLE_INPUT"],
                     "actually_trained":sum(r["model_action"]=="TRAINED" for r in records),"rank_invariance":True,
                     "all_one_path":all(r["exact_score_paths"]==1 for r in records)})
    print("fit",code,len(records),flush=True)
