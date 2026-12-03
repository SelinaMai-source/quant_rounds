"""Matched native .8/.8 single-head XGB fits and original rank-percentile ensembles."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
import json

import numpy as np
import pandas as pd
from xgboost import XGBRanker

from first_board_hermes.baseline import RankerConfig, rolling_train_predict
from first_board_hermes.labels import attach_exit_aligned_labels
from core.paths import FS00263_FEATURES
from core.round27.io import write_json, write_parquet
from core.round28.contract import digest
from core.round28.train import frame_digest
from core.round7.train import ensemble_rank_pct
from core.stock_readonly import sha256_file

from .contract import E0, EXPERIMENTS, MATURITY, OOS_BRIDGE, SEEDS, TARGET
from .legacy import ranks

KEYS = ["trade_date", "instrument_id"]
PRED = ["signal_date","instrument_id","score"]
YEARS = range(2018,2027)


def prepare(root):
    features = pd.read_parquet(root/"factors/factors.parquet")
    t, c = (pd.read_parquet(root/"data"/f"{n}.parquet") for n in ("training","candidates"))
    base = list(FS00263_FEATURES)
    t = t.loc[t["trade_date"].dt.year.between(2015,2025)].replace([np.inf,-np.inf],np.nan).sort_values(KEYS)
    c = c.loc[c["trade_date"].dt.year.between(2018,2026)].replace([np.inf,-np.inf],np.nan).sort_values(KEYS)
    t = t.merge(features,on=KEYS,how="left",validate="one_to_one")
    c = c.merge(features,on=KEYS,how="left",validate="one_to_one")
    write_parquet(root/"private/diagnostic_panel.parquet", c)
    eligible = c.dropna(subset=base).reset_index(drop=True)
    training = t.dropna(subset=base+[TARGET]).reset_index(drop=True)
    groups = {}
    for y in YEARS:
        mature = training["trade_date"].dt.year.between(y-3,y-1) & training[MATURITY].lt(pd.Timestamp(y,1,1))
        past = training.loc[mature].copy()
        keep = past.groupby("trade_date")["instrument_id"].transform("size").ge(2)
        past = past.loc[keep].reset_index(drop=True)
        test = eligible.loc[eligible["trade_date"].dt.year.eq(y)].reset_index(drop=True)
        groups[y] = (past,test)
    return training, eligible, groups


def _job(item):
    code,feature,seed,train,candidate,identity,root,signature,resume = item
    names = list(FS00263_FEATURES)+([feature] if feature else [])
    factory = sha256_file(Path(__import__("first_board_hermes.baseline",fromlist=["__file__"]).__file__))
    key = digest([signature,names,seed,identity["model_params"],factory])
    case = root/"private/models"/code/f"seed{seed}"
    marker = case/"cache_identity.json"
    wanted = {"key": key,"order": names,"seed":seed,"feature_set_sha256":digest(names)}
    score_file = case/"predictions.parquet"
    prior = json.loads(marker.read_text()) if resume and marker.exists() else {}
    if prior.get("key") == key and score_file.exists() and sha256_file(score_file) == prior.get("prediction_sha256") and all(
        (case/p).exists() and sha256_file(case/p)==h for p,h in prior.get("model_sha256",{}).items()
    ):
        prediction = pd.read_parquet(score_file)
        actual = prior["mode"]
    elif code == E0:
        legacy = root/"private/legacy_refit"/f"seed{seed}"
        parity = json.loads((root/"audit/legacy_reproduction.json").read_text())
        audited_hashes = {x["file"]:x["sha256"] for x in parity["seed_model_artifacts"]}
        fit_slices=[]
        for year in YEARS:
            span = train["trade_date"].dt.year.between(year-3,year-1) & train[MATURITY].lt(pd.Timestamp(year,1,1))
            rows = train.loc[span]
            paired=rows.groupby("trade_date")["instrument_id"].transform("size").ge(2)
            fold = rows.loc[paired]
            archived_source = pd.read_parquet(identity["panel_paths"]["training_panel"],
                                               columns=KEYS+names+[TARGET,MATURITY])
            archived_source = archived_source.replace([np.inf,-np.inf],np.nan).dropna(subset=names+[TARGET])
            old = archived_source.loc[archived_source["trade_date"].dt.year.between(year-3,year-1) & archived_source[MATURITY].lt(pd.Timestamp(year,1,1))]
            old = old.loc[old.groupby("trade_date")["instrument_id"].transform("size").ge(2)].sort_values(KEYS)
            if frame_digest(fold[KEYS+names+[TARGET,MATURITY]]) != frame_digest(old[KEYS+names+[TARGET,MATURITY]]):
                raise RuntimeError("E0 reuse would differ from the matched training input")
            subset = candidate.loc[candidate["trade_date"].dt.year.eq(year)]
            model_name = f"models/xgbranker_{year-3}_{year-1}_to_{year}.json"
            mpath = legacy/model_name
            if sha256_file(mpath) != audited_hashes[str(mpath.relative_to(root))]:
                raise AssertionError("Rebuilt historical E0 model hash mismatch")
            estimator = XGBRanker(n_jobs=2)
            estimator.load_model(mpath)
            f = subset[KEYS].rename(columns={"trade_date":"signal_date"}).copy()
            f["score"] = estimator.predict(subset[names].to_numpy(dtype=np.float32))
            f["predict_year"] = year
            f["fold_train_start"] = year-3
            f["fold_train_end"] = year-1
            fit_slices.append(f)
        prediction = pd.concat(fit_slices,ignore_index=True)
        prediction = prediction.sort_values(["signal_date","score","instrument_id"],ascending=[True,False,True],kind="stable").reset_index(drop=True)
        original = pd.read_parquet(legacy/"predictions.parquet",columns=PRED)
        equal = prediction.loc[prediction["signal_date"].lt(OOS_BRIDGE),PRED].reset_index(drop=True)
        pd.testing.assert_frame_equal(equal,original,check_exact=True)
        wanted["legacy_relative"] = str(legacy.relative_to(root))
        write_parquet(score_file,prediction)
        for file in (legacy/"models").glob("*.json"):
            to=case/"models"/file.name
            to.parent.mkdir(parents=True,exist_ok=True)
            if not to.exists():
                to.symlink_to(file)
            if sha256_file(to)!=sha256_file(file):
                raise RuntimeError("E0 archive model link mismatch")
        actual = "REUSED_MATCHED_LEGACY_REFIT"
    else:
        config=RankerConfig(**{**identity["model_params"],"random_state":seed})
        prediction, meta=rolling_train_predict(train,candidate,case,features=names,config=config,
                                             target=TARGET,label_end_column=MATURITY,
                                             first_prediction_year=2018,last_prediction_year=2026,
                                             native_nan_features=[feature], required_features=FS00263_FEATURES)
        for keyrow in meta["folds"]:
            y=keyrow["predict_year"]
            label=train["trade_date"].dt.year.between(y-3,y-1)&train[MATURITY].lt(pd.Timestamp(y,1,1))
            fit=train.loc[label]
            fit=fit.loc[fit.groupby("trade_date")["instrument_id"].transform("size").ge(2)]
            if len(fit)!=keyrow["train_rows"]:
                raise AssertionError("new feature dropped matched training rows")
        actual="RETRAINED"
    keys=prediction[K_PRED].rename(columns={"signal_date":"trade_date"}).sort_values(KEYS).reset_index(drop=True)
    if not keys.equals(candidate[KEYS].sort_values(KEYS).reset_index(drop=True)):
        raise AssertionError("new feature dropped matched prediction keys")
    hashes = {str(p.relative_to(case)):sha256_file(p) for p in sorted((case/"models").glob("*.json"))}
    if len(hashes)!=9:
        raise AssertionError("expected all nine annual models")
    meta = {**wanted,"mode":actual,"prediction_sha256":sha256_file(score_file),"model_sha256":hashes,"rows":len(prediction),
            "prediction_file":str(score_file.relative_to(root))}
    write_json(marker,meta)
    print(code,seed,actual,len(prediction),flush=True)
    return code,seed,prediction[PRED],meta


K_PRED=["signal_date","instrument_id"]


def pending(root, candidate):
    subset=candidate.loc[candidate["trade_date"].ge(OOS_BRIDGE),KEYS].copy()
    m=pd.read_parquet(root/"data/market.parquet",filters=[("trade_date",">=",pd.Timestamp(OOS_BRIDGE))])
    ds=pd.DatetimeIndex(m["trade_date"].unique()).sort_values()
    calendar=pd.DataFrame({"trade_date":ds,"cal_idx":np.arange(len(ds))})
    subset=subset.merge(calendar,on="trade_date",validate="many_to_one")
    m=m.loc[m["instrument_id"].isin(subset["instrument_id"].unique())].merge(calendar,on="trade_date",validate="many_to_one")
    labeled,_=attach_exit_aligned_labels(subset,m)
    reasons=["no_executable_exit_before_cutoff","sell_limit_up_hold","sell_paused_or_zero_volume","sell_one_price_limit_down"]
    f=labeled.loc[labeled["label_exit_rule_reason"].isin(reasons)|labeled["trade_date"].eq(ds[-1]),KEYS]
    h=candidate.loc[candidate["trade_date"].lt("2026")&candidate[MATURITY].gt("2025-12-31"),KEYS]
    done=pd.concat([h.assign(stage="stage1_2018_2025"),f.assign(stage="stage2_2026_0101_1130")]).assign(reason="PENDING")
    write_parquet(root/"private/pending_keys.parquet",done)
    done.groupby(["stage","trade_date","reason"]).size().rename("rows").to_csv(root/"audit/pending_labels.csv")


def fit(root,identity,workers,resume):
    train,candidates,folds=prepare(root)
    cols=KEYS+list(FS00263_FEATURES)+[TARGET,MATURITY]
    forecasts=KEYS+list(FS00263_FEATURES)
    registration=json.loads((root/"audit/preregistration.json").read_text())["sha256"]
    factors=json.loads((root/"audit/factors.json").read_text())["sha256"]
    signature=digest([registration, factors, frame_digest(train[cols]),frame_digest(candidates[forecasts])])
    recording=[]
    for y,(fit,test) in folds.items():
        for code,n in EXPERIMENTS.items():
            recording.append({"experiment":code,"year":y,"fit_rows":len(fit),"pred_rows":len(test),
                              "latest_label":str(fit[MATURITY].max().date()),"fit_keys_sha256":frame_digest(fit[KEYS]),
                              "pred_keys_sha256":frame_digest(test[KEYS]),"new_col_fit_nonmissing":int(fit[n].notna().sum()) if n else len(fit),
                              "new_col_pred_nonmissing":int(test[n].notna().sum()) if n else len(test)})
    pd.DataFrame(recording).to_csv(root/"audit/matched_folds.csv",index=False)
    jobs=[]
    for code,feature in EXPERIMENTS.items():
        job_columns=cols+([feature] if feature else [])
        for seed in SEEDS:
            jobs.append((code,feature,seed,train[job_columns],candidates[job_columns],identity,root,signature,resume))
    scopes, model_rows = {},[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        for code,seed,score,meta in pool.map(_job,jobs):
            scopes.setdefault(code,{})[seed]=score
            for path, sha in meta["model_sha256"].items():
                model_rows.append({"experiment":code,"seed":seed,"year":int(Path(path).stem[-4:]),"feature_order":"+".join(meta["order"]),
                                   "feature_set_sha256":meta["feature_set_sha256"],"train_version":signature,"cache_key":meta["key"],
                                   "model_path":str(Path(meta["prediction_file"]).parent/path),"model_sha256":sha,
                                   "prediction_path":meta["prediction_file"],"prediction_sha256":meta["prediction_sha256"],"mode":meta["mode"]})
    hashes={}
    seed_evidence=[]
    for code,predictions in scopes.items():
        ordered=[predictions[s] for s in SEEDS]
        for a,b in combinations(SEEDS,2):
            pair=predictions[a].merge(predictions[b],on=K_PRED,suffixes=("_a","_b"),validate="one_to_one")
            daily=pair.groupby("signal_date")[["score_a","score_b"]].rank()
            daily["signal_date"]=pair["signal_date"].to_numpy()
            rho=daily.groupby("signal_date").apply(lambda x:x["score_a"].corr(x["score_b"]) if x["score_a"].nunique()>1 and x["score_b"].nunique()>1 else np.nan,include_groups=False)
            joins=ranks(predictions[a]).query("rank==1").merge(ranks(predictions[b]).query("rank==1"),on="signal_date")
            seed_evidence.append({"experiment":code,"seed_a":a,"seed_b":b,"mean_daily_rank_rho":rho.mean(),
                                  "top1_same":int(joins["instrument_id_x"].eq(joins["instrument_id_y"]).sum()),
                                  "top1_days":len(joins),"top1_same_rate":joins["instrument_id_x"].eq(joins["instrument_id_y"]).mean()})
        avg=ensemble_rank_pct(ordered)
        path=root/"private/scopes"/f"{code}.parquet"
        write_parquet(path,avg)
        hashes[code]=sha256_file(path)
    pd.DataFrame(seed_evidence).to_csv(root/"audit/seed_rank_agreement.csv",index=False)
    pd.DataFrame(model_rows).to_csv(root/"audit/models.csv",index=False)
    pending(root,candidates)
    write_json(root/"audit/fit.json",{"status":"COMPLETE","train_fingerprint":signature,"scopes":hashes,"models":len(model_rows),
               "reused_legacy_refit_models":sum(row["mode"]=="REUSED_MATCHED_LEGACY_REFIT" for row in model_rows),
               "actual_new_experiment_seed_fits":sum(row["mode"]=="RETRAINED" for row in model_rows),
               "matched_train_and_oof_keys":True,"year_2026_maturity":str(folds[2026][0][MATURITY].max().date())})
