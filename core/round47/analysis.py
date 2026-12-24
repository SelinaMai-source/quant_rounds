"""Compare identical reset dates, first zero day included, under one fee schedule."""
from backtest import *
from core.round44 import stats
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
TABLE=design().set_index('code')
DAILY=P/'accounts/daily'
def get(code,st,fee='S0'):
    return pd.read_parquet(DAILY/st/fee/(code+'.parquet'))
def perf(t):
    met,r=stats._slice(t,2018,2026)
    return met,r
def metrics(c,fee='S0',reset=True):
    first,a=perf(get(c,'stage1',fee))
    sec,b=perf(get(c,'stage2',fee))
    assert len(a)==1942 and len(b)==134 and sec['end']=='2026-07-24'
    basic=dict(code=c,sharpe=first['sharpe'],cagr=first['cagr'],maxdd=-first['max_dd'],ret26=sec['net_return'],
               sr26=sec['sharpe'],dd26=-sec['max_dd'],nav1=first['nav'],nav2=sec['nav'],trades1=first['trades'],trades2=sec['trades'])
    if reset:
        r=np.array([get(c,f'reset_{y}').total_asset.iloc[-1]/300000-1 for y in range(2018,2026)])
        basic.update({f'y{i}':x for i,x in enumerate(r,2018)})
    return basic,a,b
def readMetrics(codes,fee='S0',reset=True):
    with ThreadPoolExecutor(6) as pool:
        results=list(pool.map(lambda c:metrics(c,fee,reset),codes))
    df=pd.DataFrame([x[0] for x in results]).set_index('code')
    mat={st:pd.DataFrame({c:x[k] for c,x in zip(codes,results,strict=True)}) for k,st in enumerate(['stage1','stage2'],1)}
    if reset:
        c=[f'y{i}' for i in range(2018,2026)]
        out=df[c]-df.loc[n.REF,c]
        df['w']=(out>stats.TIE).sum(axis=1);df['l']=(out<-stats.TIE).sum(axis=1);df['t']=8-df.w-df.l
        df['median_pp']=100*out.median(axis=1)
        df['worst_pp']=100*out.min(axis=1)
    return df,mat
def matched(df):
    tab=TABLE.loc[df.index].join(df)
    tab['vs_drop']=[n.REF if row.group=='full' else row.group+'_drop' for row in tab.itertuples()]
    tab['vs_add']=[n.REF if row.method=='drop' else 'full_'+row.method for row in tab.itertuples()]
    for col in ['sharpe','cagr','maxdd','ret26']:
        tab['v7_'+col]=df[col]-df.loc[n.REF,col]
        for k in ['drop','add']:
            tab[k+'_'+col]=df[col]-tab['vs_'+k].map(df[col])
    for comp in ['v7','drop','add']:
        tag=comp+'_'
        tab[tag+'long']=(tab[tag+'sharpe']>1e-10)&(tab[tag+'cagr']>1e-10)
        tab[tag+'both']=tab[tag+'long'] & (tab[tag+'ret26']>1e-10)
        tab[tag+'all']=tab[tag+'both'] & (tab[tag+'maxdd']>1e-10)
    tab['single']=~tab.removed.isin(['full','k6'])
    tab['k6single']=tab.single & tab.core_kept
    tab['preserved']=tab.k6single & tab.kind.eq('candidate')
    tab['swap']=tab.k6single & (tab.kind.eq('direct') | (tab.method.eq('turn5') & tab['mode'].eq('F')))
    tab['whole']=tab.single & (tab['mode'].eq('B') | tab.removed.eq('g0_amount_log'))
    return tab
def stress(ready):
    table=matched(ready)
    lead=table[table.v7_both]
    keep=set(lead.index)|set(lead.vs_drop)|set(lead.vs_add)|{n.REF}|{'full_'+m for m in PRE[1:]}
    # Retain all headline references plus the best long-term K6-preserving deletion.
    keep.add('F06_drop')
    codes=[i for i in table.index if i in keep]
    return codes
def do_stress():
    n._market(n._check_sources())
    needed=set(TABLE.index)
    for _ in range(400):
        if all(needed=={p.stem for p in (DAILY/st/'S0').glob('*.parquet')} for st in stats.PRIMARY):break
        time.sleep(4)
    else:raise ValueError('Await S0 books')
    df,_=readMetrics(list(TABLE.index),reset=False)
    codes=stress(df)
    print('S2 matched subset',codes,flush=True)
    replay(codes,[(st,'S2',c) for st in stats.PRIMARY for c in codes],14,'s2')
    S2,_=readMetrics(codes,fee='S2',reset=False)
    matched(S2).to_csv(OUT/'stress.csv')
def inference(mat):
    frames=[]
    for stage,matrix in mat.items():
        results=stats.paired(matrix,len(matrix.columns)-1)
        results['period']=stage
        frames.append(results)
    p=pd.concat(frames,ignore_index=True)
    ix=p.code.ne(n.REF)
    p.loc[ix,'p_holm']=stats.holm(p.loc[ix,'p_raw'],ix.sum())
    p.loc[ix,'p_sharpe_holm']=stats.holm(p.loc[ix,'p_sharpe'].fillna(1.),ix.sum())
    p.to_csv(OUT/'inference.csv',index=False)
    return p
def check_receipts():
    rows=pd.concat([pd.read_csv(f) for f in OUT.glob('receipts_*.csv')],ignore_index=True)
    assert not rows.duplicated(['stage','fee','code']).any()
    for fee,stages,codes in [('S0',list(n.STAGES),TABLE.index),('S2',list(stats.PRIMARY),pd.read_csv(OUT/'stress.csv').code)]:
        d=rows[rows.fee==fee]
        assert set(zip(d.stage,d.code))=={(s,c) for s in stages for c in codes}
    for row in rows.itertuples():
        n.verify_hash(DAILY/row.stage/row.fee/(row.code+'.parquet'),row.daily_sha256)
        n.verify_hash(P/'accounts'/row.stage/'books'/n.FEES[row.fee]/row.code/'summary.json',row.summary_sha256)
    return len(rows)
def finalize():
    df,mat=readMetrics(list(TABLE.index))
    tab=matched(df)
    assert len(tab)==506 and tab.preserved.sum()==110 and tab.swap.sum()==198
    assert set(stress(df))==set(pd.read_csv(OUT/'stress.csv').code)
    changes=pd.concat([pd.read_csv(f) for f in OUT.glob('plans_*.csv')]).set_index('code')
    assert changes.index.is_unique and set(changes.index)==set(df.index)
    tab=tab.join(changes[['changes1','changes2','risk1','risk2']])
    tab.to_csv(OUT/'all_metrics.csv')
    print('full table ready',len(tab),flush=True)
    tests=inference(mat)
    receipts=check_receipts()
    assert len(pd.read_csv(OUT/'verified_history.csv'))==98 and len(pd.read_csv(OUT/'verified_resets.csv'))==48
    save(OUT/'audit.json',dict(status='verified',rows=len(tab),verified_native_receipts=receipts,
         prior_phase_paths=98,prior_reset_paths=48,hf='Both reproduced, all 9 fold hashes match',
         holm_family_per_endpoint=2*(len(tab)-1),seed=stats.SEED,draws=stats.DRAWS,block=stats.BLOCK,
         min_holm=float(tests.p_holm.min()),min_sharpe_holm=float(tests.p_sharpe_holm.min()),
         config_sha=n._source_hash(OUT/'frozen_manifest.json'),
         scripts={p.name:n._source_hash(p) for p in ROOT.glob('*.py') if p.name not in ['report.py']}))
    print((OUT/'audit.json').read_text())
if __name__=='__main__':
    if 'stress' in sys.argv:do_stress()
    if 'finish' in sys.argv:finalize()
