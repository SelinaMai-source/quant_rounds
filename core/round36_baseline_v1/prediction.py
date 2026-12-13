"""Frozen out-of-year inference, same-day permutations and raw IC diagnostics."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

import numpy as np
import pandas as pd
import xgboost

from core.round27.io import write_text, write_json
from core.round28.train import frame_digest
from core.round30_r7_v1.baseline import KEYS, SIG, fuse, read
from core.round35_r7_v1.contract import HEADS
from core.round7.train import ensemble_rank_pct
from core.stock_readonly import sha256_file
from first_board_hermes.baseline import daily_five_bin_relevance

from .native import FIELDS, SHARED


def group_correlation(x,y,groups,*,rank=False):
    pair=pd.DataFrame({"x":x,"y":y,"day":groups}).dropna()
    if pair.empty:
        return pd.Series(dtype=float)
    if rank:
        pair[["x","y"]]=pair.groupby("day")[["x","y"]].rank()
    index=pair.day
    residual=pair[["x","y"]]-pair.groupby("day")[["x","y"]].transform("mean")
    x,y=residual.x,residual.y
    ss=pd.DataFrame({"xx":x*x,"yy":y*y,"xy":x*y}).groupby(index).sum()
    n=pair.groupby("day").size()
    return (ss.xy/np.sqrt(ss.xx*ss.yy)).where(n>=3)


def ndcg(frame,k):
    # Stable by symbol for output ranks; for NDCG equal scores share mean gain.
    w=frame.dropna(subset=["relevance"]).copy()
    if w.empty:
        return np.nan,0
    days=w.groupby("trade_date").size()
    w=w[w.trade_date.isin(days.index[days.ge(2)])]
    if w.empty:
        return np.nan,0
    w["tied"]=w.groupby(["trade_date","score"]).relevance.transform("mean")
    def dcg(score,gain):
        z=w.sort_values(["trade_date",score,"instrument_id"],ascending=[True,False,True])
        order=z.groupby("trade_date").cumcount()
        z=z.loc[order.lt(k)]
        return (z[gain]/np.log2(order.loc[z.index]+2)).groupby(z.trade_date).sum()
    a,b=dcg("score","tied"),dcg("relevance","relevance")
    val=(a/b).where(b.gt(0),0.)
    return float(val.mean()),len(val)


def top_changes(old,new):
    keys=SIG
    def slots(frame,n):
        s=frame.sort_values(["signal_date","score","instrument_id"],ascending=[True,False,True],kind="stable")
        s=s.groupby("signal_date").head(n)
        if n==1:
            return s.set_index("signal_date").instrument_id
        return s.groupby("signal_date").instrument_id.agg(lambda row:tuple(sorted(row)))
    return tuple(float(slots(old,k).ne(slots(new,k)).mean()) for k in (1,2))


def permute_indices(days,rng):
    index=np.arange(len(days))
    df=pd.Series(days)
    for inds in df.groupby(df).indices.values():
        index[inds]=rng.permutation(inds)
    return index


def predict_year(root,old,source,year,config):
    receipt=pd.read_csv(source/"result/round30_r7_v1/audit/model_reuse_and_training.csv")
    receipt=receipt[(receipt.year==year)&receipt.variant.eq("base")]
    finish=pd.Timestamp("2026-11-30") if year==2026 else pd.Timestamp("2026-11-30")
    outputs={}; baseline={}; permutation=[]; raw=[]; shap=[]; diagnostics=[]
    for head in HEADS:
        candidates=pd.read_parquet(root/f"data/{head.name}_candidates.parquet",
                                   filters=[("trade_date",">=",pd.Timestamp(year,1,1)),
                                            ("trade_date","<",pd.Timestamp(year+1,1,1))]).sort_values(KEYS)
        mature=candidates[head.label_end_column].le(finish)
        yraw=candidates[head.target].where(mature)
        for field in head.features:
            x=candidates[field]
            for sample in ("RAW_CANDIDATES","COMPLETE_CASE"):
                take=pd.Series(True,index=candidates.index) if sample=="RAW_CANDIDATES" else candidates[list(head.features)].notna().all(axis=1)
                ic=group_correlation(x[take],yraw[take],candidates.trade_date[take])
                ric=group_correlation(x[take],yraw[take],candidates.trade_date[take],rank=True)
                stats={"year":year,"head":head.name,"field":field,"scope":sample,"raw_rows":int(take.sum()),
                       "coverage":float(x[take].notna().mean()),"eligible_days":int(candidates.trade_date[take].nunique()),
                       "valid_ic_days":int(ic.notna().sum()),"valid_rank_ic_days":int(ric.notna().sum()),
                       "ic":ic.mean(),"rank_ic":ric.mean(),"icir":ic.mean()/ic.std() if ic.std()>0 else np.nan,
                       "rank_icir":ric.mean()/ric.std() if ric.std()>0 else np.nan}
                raw.append(stats)
        frame=candidates.dropna(subset=list(head.features)).reset_index(drop=True)
        request=receipt.loc[receipt["head"].eq(head.name)].sort_values("seed")
        assert len(request)==5 and frame_digest(frame[KEYS])==request.iloc[0]["forecast_mask_sha256"]
        distinct={}
        for m in request.itertuples():
            model_path=source/m.model_project_path
            assert sha256_file(model_path)==m.model_sha256
            model=xgboost.Booster(params={"nthread":1}); model.load_model(model_path)
            assert model.num_features()==len(head.features)
            # Exact trees plus prediction configuration establish equivalent inference.
            key=(tuple(model.get_dump(dump_format="json")), model.save_config())
            if key not in distinct:
                distinct[key]=[model,0]
            distinct[key][1]+=1
        X=frame[list(head.features)].to_numpy(dtype=np.float32,copy=True)
        values=frame[head.target].where(frame[head.label_end_column].le(finish))
        relevance=daily_five_bin_relevance(frame.loc[values.notna()],head.target,n_bins=head.rank_n_bins).reindex(frame.index)
        split=frame[KEYS].rename(columns={"trade_date":"signal_date"})
        def score(matrix,models=tuple(distinct.values()),keys=split):
            variants=[]
            for engine,times in models:
                values=engine.inplace_predict(matrix)
                variants.extend([keys.assign(score=values)]*times)
            return ensemble_rank_pct(variants)
        base=score(X)
        actual=pd.read_parquet(old/f"private/scopes/{head.name}_base.parquet",
                               filters=[("signal_date",">=",pd.Timestamp(year,1,1)),("signal_date","<",pd.Timestamp(year+1,1,1))])
        pd.testing.assert_frame_equal(base,actual.reset_index(drop=True),check_exact=True)
        baseline[head.name]=base
        scored=base.set_index(SIG).score.reindex(pd.MultiIndex.from_frame(split)).to_numpy()
        contribution = np.zeros(len(head.features))
        shap_matrix = xgboost.DMatrix(X,nthread=1)
        for engine,times in distinct.values():
            values_per_feature = engine.predict(shap_matrix,pred_contribs=True)
            contribution += np.abs(values_per_feature[:,:-1]).mean(axis=0).astype(float)*times/5
        for field,rank_abs in zip(head.features,contribution,strict=True):
            shap.append({"year":year,"head":head.name,"field":field,"rows":len(X),"mean_abs_shap":rank_abs,
                         "target":"raw uncalibrated XGBRanker score"})
        outputs[head.name]=(frame,X,score,values,relevance,scored,head)
        diagnostics.append({"year":year,"head":head.name,"seeds":5,"unique_tree_groups":len(distinct),
                            "candidate_rows":len(frame),"archive_equal":True})
    a,b=[x[0][KEYS] for x in outputs.values()]
    pd.testing.assert_frame_equal(a,b,check_exact=True)
    rawgap=pd.read_parquet(root/"data/risk_panel.parquet",columns=SIG+["d1_open_gap"],
                           filters=[("signal_date",">=",pd.Timestamp(year,1,1)),("signal_date","<",pd.Timestamp(year+1,1,1))])
    e0f=fuse(baseline["five"],baseline["ten"],rawgap)
    for fi,field in enumerate(FIELDS):
        for rep in range(config["replicates"]):
            rng=np.random.default_rng(np.random.SeedSequence([config["seed"],year,fi,rep]))
            mapping=permute_indices(a.trade_date,rng)
            replaced={}
            for name,(frame,X,score,y,relevance,old_scores,head) in outputs.items():
                if field not in head.features:
                    continue
                ix=head.features.index(field)
                changed=X[:,ix]!=X[mapping,ix]
                z=X.copy(); z[:,ix]=X[mapping,ix]
                m=score(z)
                replaced[name]=m
                metrics=frame[KEYS].assign(score=m.set_index(SIG).score.reindex(pd.MultiIndex.from_frame(frame[KEYS])).to_numpy(),
                                           relevance=relevance)
                rho=group_correlation(metrics.score,old_scores,frame.trade_date,rank=True)
                ic=group_correlation(metrics.score,y,frame.trade_date)
                ri=group_correlation(metrics.score,y,frame.trade_date,rank=True)
                k=int(head.eval_metric.split("@")[1])
                dn,days=ndcg(metrics,k)
                prior_ndcg,_=ndcg(metrics.assign(score=old_scores),k)
                base_ic=group_correlation(old_scores,y,frame.trade_date)
                base_ri=group_correlation(old_scores,y,frame.trade_date,rank=True)
                t1,t2=top_changes(baseline[name],m)
                single=baseline | {name:m}
                f1,f2=top_changes(e0f,fuse(single["five"],single["ten"],rawgap))
                permutation.append({"year":year,"field":field,"scope":name,"replicate":rep,"rows":len(z),
                    "effective_rows":int(changed.sum()),"effective_fraction":float(changed.mean()),"ndcg_k":k,
                    "ndcg_days":days,"e0_ndcg":prior_ndcg,"permuted_ndcg":dn,"ndcg_drop":prior_ndcg-dn,
                    "ic_drop":base_ic.mean()-ic.mean(),"rank_ic_drop":base_ri.mean()-ri.mean(),
                    "score_rank_corr":rho.mean(),"top1_change":t1,"top2_change":t2,
                    "fused_top1_change":f1,"fused_top2_change":f2})
            if field in SHARED:
                t1,t2=top_changes(e0f,fuse(replaced["five"],replaced["ten"],rawgap))
                permutation.append({"year":year,"field":field,"scope":"both","replicate":rep,"rows":len(mapping),
                    "effective_rows":int((a.index.to_numpy()!=mapping).sum()),"effective_fraction":float((a.index.to_numpy()!=mapping).mean()),
                    "fused_top1_change":t1,"fused_top2_change":t2})
    return raw,permutation,shap,diagnostics


def run(repo,root,old,workers):
    protocol=read(root/"protocol.json")
    args=partial(predict_year,root,old,root.parents[1],config=protocol["permutations"])
    with ProcessPoolExecutor(min(9,workers),mp_context=get_context("fork")) as pool:
        all_rows=list(pool.map(args,range(2018,2027)))
    for i,name in enumerate(("raw_ic","permutation_replicates","shap","inference_validation")):
        frame=pd.DataFrame(record for row in all_rows for record in row[i])
        write_text(root/f"{name}.csv",frame.to_csv(index=False))
        if i==1:
            selected=["ndcg_drop","ic_drop","rank_ic_drop","score_rank_corr","top1_change","top2_change",
                      "fused_top1_change","fused_top2_change","effective_fraction"]
            collapsed=frame.groupby(["field","scope","year"])[selected].agg(["mean","std"])
            collapsed.columns=["_".join(x) for x in collapsed.columns]
            write_text(root/"permutation_summary.csv",collapsed.reset_index().to_csv(index=False))
    write_json(root/"prediction_status.json",{"completed_years":9,"replicates":20,
                "diagnostic_no_account":True,"pair_mapping":"same date and same permuted security across both heads"})
