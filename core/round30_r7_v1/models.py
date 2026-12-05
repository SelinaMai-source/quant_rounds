"""Reuse verified original and additive models independently of forecast caches."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from first_board_hermes import baseline as native

from core.round27.io import write_json, write_parquet
from core.round28.train import frame_digest
from core.round7.train import assert_seed_rank_invariance, ensemble_rank_pct
from core.stock_readonly import sha256_file

from .baseline import FROZEN_END, KEYS, PRED, SIG, YEARS, fit_panel, order, read, score_model, verify_hash
from .contract import BASE, HEADS, REPO, SEEDS, VARIANTS, digest, model_parameters

FACTORY = Path(native.__file__)


def params(head,seed):
    return {**model_parameters(seed),"eval_metric":head.eval_metric,"rank_n_bins":head.rank_n_bins}


def matches_report(report,head,names,seed,year,fit_rows):
    fold=next(f for f in report["folds"] if f["predict_year"]==year)
    return (report["features"]==names and report["target"]==head.target and report["label_end_column"]==head.label_end_column
            and fold["train_years"]==[year-3,year-1] and fold["train_rows"]==fit_rows
            and all(report["ranker"].get(k)==v for k,v in params(head,seed).items()))


def pretrained(record, at, head, names, seed, year, fit, fc):
    path=at/"private/models"/record["cache_id"]
    md=path/f"models/xgbranker_{year-3}_{year-1}_to_{year}.json"
    ref=path/"predictions.parquet"
    report=read(path/"training_report.json")
    if not matches_report(report,head,names,seed,year,len(fit)):
        raise AssertionError("Verified former-round model report has inconsistent ranks or labels")
    verify_hash(md,record["model_sha256"])
    if sha256_file(FACTORY)!=record["factory_sha256"]:
        return None
    if record["forecast_values_sha256"]==frame_digest(fc[KEYS+names]) and record["forecast_mask_sha256"]==frame_digest(fc[KEYS]):
        verify_hash(ref,record["prediction_sha256"])
        return md,pd.read_parquet(ref,columns=PRED),"REUSED_VERIFIED_MODEL_AND_PREDICTION",0
    verify_hash(ref,record["prediction_sha256"])
    original=pd.read_parquet(at/"private"/f"{head.name}_diagnostics.parquet",columns=KEYS+names)
    original=original.loc[original["trade_date"].dt.year.eq(year)].dropna(subset=list(head.features)).sort_values(KEYS)
    if frame_digest(original[KEYS+names])!=record["forecast_values_sha256"]:
        scored=score_model(md,head,fc,names)
        return md,scored,"REUSED_VERIFIED_MODEL_RESCORED_YEAR",fc["trade_date"].nunique()
    old=original.assign(value=pd.util.hash_pandas_object(original[names],index=False).to_numpy())
    new=fc.assign(value=pd.util.hash_pandas_object(fc[names],index=False).to_numpy())
    common=old[KEYS+["value"]].merge(new[KEYS+["value"]],on=KEYS,how="outer",suffixes=("_old","_new"),validate="one_to_one")
    dates=common.loc[common["value_old"].ne(common["value_new"]),"trade_date"].unique()
    keep=pd.read_parquet(ref,columns=PRED).loc[lambda x:~x["signal_date"].isin(dates)]
    updated=fc.loc[fc["trade_date"].isin(dates)]
    score=pd.concat([keep,score_model(md,head,updated,names)],ignore_index=True) if len(updated) else keep
    return md,order(score),"REUSED_VERIFIED_MODEL_RESCORED_DATES",len(dates)


def _one(job):
    head_name,year,variant,symbol,fit,fc,prior,original,project,root,resume=job
    head=HEADS[head_name]
    names=list(head.features)+([symbol] if symbol else [])
    train_sig=frame_digest(fit[KEYS+[head.target,head.label_end_column]+names])
    pred_sig=frame_digest(fc[KEYS+names])
    signature=digest([sha256_file(FACTORY),head.to_dict(),train_sig,pred_sig,variant,SEEDS])
    target=root/"private"/"head_models"/head_name/variant/str(year)
    path=target/"ensemble.parquet"
    memo=target/"verified.json"
    if resume and memo.is_file() and path.is_file():
        x=read(memo)
        if x["signature"]==signature and x["ensemble_sha256"]==sha256_file(path) and all(
            sha256_file(project/r["model_project_path"])==r["model_sha256"] for r in x["rows"]
        ):
            return (head_name,year,variant),pd.read_parquet(path),x["rows"],True
    trials,rows=[],[]
    for seed in SEEDS:
        used=None
        if variant=="base":
            lock=original[seed]
            model=project/lock["model"]
            verify_hash(model,lock["model_sha256"])
            if train_sig!=lock["fit_values_sha256"]:
                raise AssertionError("Original R7 model training inputs differ")
            old_slice=fc.loc[fc["trade_date"].le(FROZEN_END)]
            if frame_digest(old_slice[KEYS+names])!=lock["forecast_values_sha256"]:
                raise AssertionError("Original R7 forecast inputs differ through July 1")
            raw=project/f"result/round7/models/{head_name}/seed{seed}/predictions.parquet"
            verify_hash(raw,lock["prediction_source_sha256"])
            prev=pd.read_parquet(raw,columns=PRED)
            prev=prev.loc[prev["signal_date"].dt.year.eq(year)]
            add=fc.loc[fc["trade_date"].gt(FROZEN_END)]
            used=(model,order(pd.concat([prev,score_model(model,head,add)])) if len(add) else prev,
                  "REUSED_R7_ARCHIVE_PREDICTED_EXTENSION" if len(add) else "REUSED_R7_ARCHIVE_MODEL_AND_PREDICTION",
                  add["trade_date"].nunique())
        elif seed in prior:
            oldroot,row=prior[seed]
            if (row["fit_values_sha256"]==train_sig and row["fit_mask_sha256"]==frame_digest(fit[KEYS])
                and row["label"]==head.target and row["maturity_column"]==head.label_end_column):
                used=pretrained(row,oldroot,head,names,seed,year,fit,fc)
        if used is None:
            cfg=native.RankerConfig(**params(head,seed))
            folder=target/f"seed{seed}"
            scores,tr=native.rolling_train_predict(fit,fc,folder,features=names,config=cfg,target=head.target,
                       label_end_column=head.label_end_column,first_prediction_year=year,last_prediction_year=year,
                       required_features=head.features,native_nan_features=[symbol])
            if not matches_report(tr,head,names,seed,year,len(fit)):
                raise AssertionError("New model did not use the frozen training mask")
            used=(folder/f"models/xgbranker_{year-3}_{year-1}_to_{year}.json",scores[PRED],"TRAINED",fc["trade_date"].nunique())
        model,scores,mode,days=used
        observed=scores[SIG].rename(columns={"signal_date":"trade_date"}).sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(observed,fc[KEYS],check_exact=True)
        rows.append({"head":head_name,"year":year,"variant":variant,"seed":seed,"mode":mode,"reforecast_days":int(days),
                     "actual_features":names,"training_rows":len(fit),"prediction_rows":len(fc),"forecast_values_sha256":pred_sig,
                     "training_values_sha256":train_sig,"fit_mask_sha256":frame_digest(fit[KEYS]),"forecast_mask_sha256":frame_digest(fc[KEYS]),
                     "max_label_maturity":str(fit[head.label_end_column].max().date()),
                     "new_fit_observed":int(fit[symbol].notna().sum()) if symbol else len(fit),
                     "new_forecast_observed":int(fc[symbol].notna().sum()) if symbol else len(fc),
                     "model_project_path":str(model.relative_to(project)),"model_sha256":sha256_file(model),
                     "prediction_values_sha256":frame_digest(order(scores[PRED]))})
        trials.append(scores[PRED])
    assert_seed_rank_invariance(trials)
    out=ensemble_rank_pct(trials)
    unique=len({r["prediction_values_sha256"] for r in rows})
    for r in rows:
        r["seed_rank_invariance"]=True
        r["unique_actual_seed_prediction_paths"]=unique
    write_parquet(path,out)
    write_json(memo,{"signature":signature,"ensemble_sha256":sha256_file(path),"rows":rows})
    print(head_name,year,variant,"/".join(sorted({r["mode"] for r in rows})),flush=True)
    return (head_name,year,variant),out,rows,False


def train(project,root,workers,resume):
    original=pd.read_csv(root/"audit/original_models.csv")
    legacy={}
    for version in ("round28","round29"):
        path=project/"result"/version
        index=path/"audit/model_hashes.csv"
        verify_hash(index,sha256_file(REPO/"result"/version/"audit/model_hashes.csv"))
        audit=pd.read_csv(index)
        for r in audit.loc[audit["variant"].isin(VARIANTS) & audit["variant"].ne("base")].to_dict("records"):
            key=(r["head"],r["year"],r["variant"],r["seed"])
            if key in legacy:
                raise RuntimeError("Ambiguous previous model cache identity")
            legacy[key]=(path,r)
    factor=pd.read_parquet(root/"factors/factor_panel.parquet")
    local_prereg=read(root/"audit/preregistration.json")["sha256"]
    jobs=[]
    for name,head in HEADS.items():
        t,c=[pd.read_parquet(root/"data"/f"{name}_{f}.parquet").replace([np.inf,-np.inf],np.nan).merge(
            factor,on=KEYS,how="left",validate="one_to_one") for f in ("train","candidates")]
        write_parquet(root/"private"/f"{name}_diagnostic_panel.parquet",c)
        c=c.dropna(subset=list(head.features))
        for year in YEARS:
            ff=fit_panel(head,t,year)
            pp=c.loc[c["trade_date"].dt.year.eq(year)].sort_values(KEYS).reset_index(drop=True)
            old=original.loc[original["head"].eq(name)&original["year"].eq(year)].set_index("seed").to_dict("index")
            for variant, feature in VARIANTS.items():
                cols=KEYS+[head.target,head.label_end_column]+list(head.features)+([feature] if feature else [])
                pri={s:legacy[(name,year,variant,s)] for s in SEEDS if (name,year,variant,s) in legacy}
                jobs.append((name,year,variant,feature,ff[cols],pp[cols],pri,old,project,root,resume))
    results,ledger,continued={},[],0
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        for (head,year,variant),pred,rows,existing in pool.map(_one,jobs,chunksize=1):
            results.setdefault((head,variant),[]).append(pred)
            ledger.extend(rows)
            continued+=existing
    hashes={}
    for (name,variant),parts in results.items():
        p=root/"private/scopes"/f"{name}_{variant}.parquet"
        write_parquet(p,order(pd.concat(parts,ignore_index=True)))
        hashes[p.name]=sha256_file(p)
    r=pd.DataFrame(ledger)
    if not r.groupby(["head","year"])[["fit_mask_sha256","forecast_mask_sha256"]].nunique().eq(1).all().all():
        raise AssertionError("Optional feature changes the matched model universe")
    if not (pd.to_datetime(r["max_label_maturity"]).dt.year < r["year"]).all() or len(r)!=1080:
        raise AssertionError("Incomplete fits or maturity leakage")
    r.to_csv(root/"audit/model_reuse_and_training.csv",index=False)
    r.drop_duplicates(["head","year","variant"])[["head","year","variant","training_rows","prediction_rows",
           "fit_mask_sha256","forecast_mask_sha256","max_label_maturity","new_fit_observed","new_forecast_observed",
           "seed_rank_invariance","unique_actual_seed_prediction_paths"]].to_csv(root/"audit/matched_masks.csv",index=False)
    report={"status":"COMPLETE","model_references":len(r),"modes":r["mode"].value_counts().to_dict(),"resumed_groups":continued,
            "groups":len(jobs),"rank_invariance_all_groups":True,"all_groups_one_score_path":bool(r["unique_actual_seed_prediction_paths"].eq(1).all()),
            "scopes":hashes,"registration_sha256":local_prereg,"factory_sha256":sha256_file(FACTORY),"new_additive_head_groups":len(jobs)-18}
    write_json(root/"audit/training.json",report)
    print(report["modes"],flush=True)
    return report
