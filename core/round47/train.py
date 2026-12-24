"""Frozen native masks. Train only previously missing head designs, cache before risk."""
from design import *
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from hashlib import sha256

def store(tag,df,meta):
    df=n.order(df[n.PRED])
    n._same(df[n.SIG].sort_values(n.SIG),BASE['five'][n.SIG].sort_values(n.SIG))
    path=CACHE/(tag+'.parquet')
    df.to_parquet(path,index=False)
    save(CACHE/(tag+'.json'),dict(meta,score_sha=n._source_hash(path),training_domain=DOMAIN))

def cached(tag):
    f=CACHE/(tag+'.json')
    path=CACHE/(tag+'.parquet')
    if not (path.exists() and f.exists()):return False
    x=n.read(f)
    return x['training_domain']==DOMAIN and x['score_sha']==n._source_hash(path)

def fit(job):
    h,mask,extra=job
    tag=key(*job)
    if cached(tag):return tag
    head=n.HEADS[h]
    feats=names(h,mask)+([RAW[extra]] if extra else [])
    pred=[]; records=[]
    for year,train,test,rel,qid in FOLDS[h]:
        a=train[feats].to_numpy(dtype=np.float32); b=test[feats].to_numpy(dtype=np.float32)
        assert not np.isinf(a).any() and not np.isinf(b).any()
        trials=[]; models=[]
        keys=test[n.KEYS].rename(columns={'trade_date':'signal_date'})
        for seed in n.SEEDS:
            cfg=n.models.params(head,seed)
            assert cfg.pop('rank_n_bins')==head.rank_n_bins and cfg['subsample']==cfg['colsample_bytree']==1
            model=xgb.XGBRanker(**cfg)
            model.fit(a,rel,qid=qid,verbose=False)
            s=model.predict(b)
            assert np.isfinite(s).all() and model.get_booster().num_boosted_rounds()==100
            trials.append(keys.assign(score=s))
            models.append(sha256(model.get_booster().save_raw(raw_format='json')).hexdigest())
        n.train.assert_seed_rank_invariance(trials)
        pred.append(n.train.ensemble_rank_pct(trials))
        records.append(dict(year=year,train=len(a),test=len(b),maturity=str(train[head.label_end_column].max().date()),models=models))
    store(tag,pd.concat(pred,ignore_index=True),dict(features=feats,seeds=n.SEEDS,folds=records))
    return tag

def run():
    global FOLDS,BASE,DOMAIN
    v=freeze()
    domain_files=[__file__,ROOT/'design.py',OUT/'frozen_manifest.json',n.models.FACTORY,n.train.__file__,n.__file__]
    DOMAIN=n.digest([v,xgb.__version__,[n._source_hash(p) for p in domain_files]])
    raw=data()
    panels={h:n._head_panel(head) for h,head in n.HEADS.items()}
    BASE={h:p[2] for h,p in panels.items()}
    FOLDS={}
    for h,head in n.HEADS.items():
        FOLDS[h]=[]
        for y,tr,te in n._folds(head,panels[h]):
            rel=n.models.native.daily_relevance(tr,target=head.target,n_bins=head.rank_n_bins).to_numpy(dtype=np.int32)
            qid=tr.trade_date.factorize(sort=True)[0]
            a,b=[t.join(raw,on=n.KEYS,validate='one_to_one') for t in (tr,te)]
            FOLDS[h].append((y,a,b,rel,qid))
        store(key(h,'full'),BASE[h],dict(original=True,features=head.features))
        for field in head.features:
            d=n.SOURCE/'private/experts'/f'{h}_drop_{field}'
            meta=n.read(d/'training.json')
            assert meta['features']==names(h,field) and meta['data']==v
            assert {(m['year'],m['seed']) for m in meta['models']}=={(y,s) for y in range(2018,2027) for s in n.SEEDS}
            n.verify_hash(d/'head.parquet',meta['head_sha256'])
            df=pd.read_parquet(d/'head.parquet',filters=[('signal_date','<',n.CUT)])
            store(key(h,field),df,dict(reused=meta['head_sha256'],features=meta['features']))
    jobs=list(dict.fromkeys((h,d[h],d[h+'_add']) for d in design().to_dict('records') for h in HEADS if d[h+'_add'] or d[h]=='k6'))
    jobs.sort(key=lambda j:(j[2] not in ['','turn'],j[1]!='full'))
    print('Fitting',len(jobs),'head variants',flush=True)
    with ProcessPoolExecutor(16,mp_context=get_context('fork')) as pool:
        for i,tag in enumerate(pool.map(fit,jobs),1):print(i,tag,flush=True)
    for tag,mod,folder in [('hf7',h7,'round45'),('hf2',h2,'round46')]:
        frame,audit=mod.train(raw[mod.FEATURES],7)
        old=n.read(REPO/'result'/folder/'hf_folds.json')['S0']
        assert [r['prediction_values_sha256'] for r in audit]==[r['prediction_values_sha256'] for r in old]
        store(tag,frame,dict(verified=True,folds=audit))
        print('reproduced',tag,flush=True)
    save(OUT/'training.json',dict(domain=DOMAIN,new_head_fits=len(jobs),seed_models=(len(jobs)+2)*45,hf_exact=True,verified_drops=27))
if __name__=='__main__':run()
