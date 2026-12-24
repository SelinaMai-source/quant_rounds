from design import *
from core.round44 import screen
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

def compute(job):
    h,mask,kind=job
    col=RAW['open' if kind=='ores' else 'hhi']
    field=names(h,mask)
    head=n.HEADS[h]
    preds=[]
    # Use original masks, drop features from the projection only.
    for yr,fit,test in FOLDS[h]:
        def unit(frame):
            sel=frame.loc[frame.d1_open_gap.ge(n.GAP_FLOOR)].set_index(n.KEYS)
            days=sel.index.get_level_values(0)
            obs=RAW_DATA[[col]].reindex(sel.index)
            return sel,screen.center(sel[field],days).to_numpy(dtype=float),screen.center(obs,days).to_numpy(),obs,days
        train,x,z,_,days=unit(fit)
        _,f,g,obs,_=unit(test)
        y=screen.center(train[head.target],days).to_numpy(dtype=float)
        beta=np.linalg.lstsq(x,z,rcond=1e-10)[0]
        a,b=z-x@beta,g-f@beta
        slope=(a.T@y)/((a*a).sum(axis=0)+0.01*len(y))
        delta=pd.DataFrame(b,index=obs.index,columns=[col]).where(obs.notna()).mul(slope).fillna(0)
        preds.append(delta)
    delta=pd.concat(preds).sort_index()[col]
    if mask=='full' and kind=='ores':
        ref=screen.fold(head,RAW_DATA[[col]],n.CUT)[0][col]
        np.testing.assert_allclose(delta.to_numpy(),ref.to_numpy(),atol=1e-13,rtol=0)
        delta=ref
    if mask=='full' and kind=='hres':
        ref=pd.read_parquet(hhi.ARCHIVE/'five_forecast.parquet',columns=n.KEYS+['hhi_pre'],filters=[('trade_date','<',n.CUT)]).set_index(n.KEYS).sort_index().hhi_pre
        pd.testing.assert_index_equal(ref.index,delta.index)
        np.testing.assert_allclose(delta,ref,atol=1e-13,rtol=0)
        delta=ref
    path=CACHE/(key(h,mask)+'.parquet')
    n.verify_hash(path,n.read(path.with_suffix('.json'))['score_sha'])
    raw=pd.read_parquet(path)
    corrected=n._overlay(raw,PANELS[h][1],delta)
    target=CACHE/(key(h,mask,kind)+'.parquet')
    corrected.to_parquet(target,index=False)
    save(target.with_suffix('.json'),dict(score_sha=n._source_hash(target),mask=mask,fields=field,new=col,source=n._source_hash(path)))
    return job

def run():
    global RAW_DATA,FOLDS,PANELS
    RAW_DATA=data()
    PANELS={h:n._head_panel(head) for h,head in n.HEADS.items()}
    # Match the reference's pre-risk row order in the eligible test panel.
    FOLDS={}
    for h,head in n.HEADS.items():
        ps=PANELS[h]
        test=ps[2][n.SIG].rename(columns={'signal_date':'trade_date'}).merge(ps[1],on=n.KEYS,validate='one_to_one')
        FOLDS[h]=[(yr,fit,test.loc[test.trade_date.dt.year.eq(yr)]) for yr,fit,_ in n._folds(head,ps)]
    requests=list(dict.fromkeys((h,row[h],method) for row in design().to_dict('records') for h in HEADS
            for method in (['ores','hres'] if h=='five' else ['ores'])))
    with ProcessPoolExecutor(12,mp_context=get_context('fork')) as pool:
        for i,job in enumerate(pool.map(compute,requests)): print(i+1,job,flush=True)
if __name__=='__main__':run()
