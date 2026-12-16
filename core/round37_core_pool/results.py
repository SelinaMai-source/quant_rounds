"""Verify every ledger, compare matched fees and preserve year boundaries."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from functools import partial
import platform,subprocess
import numpy as np
import pandas as pd
import xgboost,zyquant
from core.round36_baseline_v1.native import STAGES,COSTS,S0,E0,bound_book,sha256_file,read,write_json,digest
from core.round36_baseline_v1.statistics import comparisons
from core.round36_baseline_v1.reporting import metrics
STRESS=list(COSTS)[2]
FIRST,SECOND=STAGES

def one(root,version,task):
    stage,fee,code=task
    parent=root.parent/'round35_r7_v1'
    path=Path(stage)/'books'/fee
    ref=parent/path/E0
    folder=ref if code==E0 else root/path/code
    original=read(ref/'summary.json')
    row=bound_book(folder,version=version,fee=fee,expect_engine=original['execution_identity'])
    nav,m=metrics(folder)
    ret=nav.daily_return.fillna(0)
    log=np.log1p(ret)
    assert abs(np.exp(log.sum())*300000-m['nav'])<.001
    return (dict(stage=stage,fee=fee,code=code,book_sha=sha256_file(folder/'summary.json'),
                 nav_sha=row['books']['nav.parquet']['sha256'],book_key=row['book_key'],
                 execution_identity=row['execution_identity'],**m),log)

def screen(accounts,yearly):
    def fee(stage,label):
        return accounts.loc[accounts.stage.eq(stage)&accounts.fee.eq(label)].set_index('code')
    rows=[]
    for stage in STAGES:
        amounts=fee(stage,S0)
        ref=amounts.loc[E0]
        for code,v in amounts.drop(index=E0).iterrows():
            diff=yearly.loc[yearly.stage.eq(stage)&yearly.code.eq(code)&yearly.fee.eq(S0),'excess_pp']
            rec=dict(code=code,stage=stage,positive_years=int((diff>1e-9).sum()),median_pp=diff.median(),
                     worst_pp=diff.min(),nav=v.nav,delta_cny=v.nav-ref.nav,sharpe=v.sharpe,
                     sharpe_delta=v.sharpe-ref.sharpe,dd_pp=(v.mdd-ref.mdd)*100,
                     cost_delta=v.cost-ref.cost,turnover_delta=v.turnover-ref.turnover)
            for label in COSTS:
                cmp=fee(stage,label).net_return
                rec[label[:2]+'_pp']=100*(cmp[code]-cmp[E0])
            rows.append(rec)
    d=pd.DataFrame(rows)
    x=d.loc[d.stage==FIRST].drop(columns='stage').set_index('code')
    x['screen_pass']=(x.positive_years>=6)&(x.S0_pp>0)&(x.S2_pp>0)&(x.dd_pp<=3)
    x=x.sort_values(['screen_pass','positive_years','median_pp','S2_pp'],ascending=False)
    x['screen_order']=range(1,len(x)+1)
    y=d.loc[d.stage==SECOND].drop(columns='stage').set_index('code')
    y['pass']=(y.S0_pp>0)&(y.S2_pp>0)
    return x.join(y.add_prefix('check_')).reset_index()

def collect(root,repo):
    design=read(root/'design.json')
    variants=sorted(design['pairs'])
    tasks=[(stage,fee,code) for stage in STAGES for fee in COSTS for code in [E0,*variants]]
    logs={}
    rows=[]
    annual=[]
    with ProcessPoolExecutor(7,mp_context=get_context('fork')) as pool:
        for row,log in pool.map(partial(one,root,design['version']),tasks,chunksize=4):
            stage,code,fee=(row[k] for k in ['stage','code','fee'])
            logs[stage,fee,code]=log
            rows.append(row)
            baseline=logs[stage,fee,E0]
            assert baseline.index.equals(log.index)
            yr=np.expm1(log.groupby(log.index.year).sum())
            ref=np.expm1(baseline.groupby(baseline.index.year).sum())
            for year,ret in yr.items():
                annual.append(dict(stage=stage,fee=fee,code=code,year=year,net_return=ret,
                    ref_return=ref[year],excess_pp=100*(ret-ref[year])))
    books=pd.DataFrame(rows)
    assert len(books)==(len(variants)+1)*8 and not books.duplicated(['stage','fee','code']).any()
    yearly=pd.DataFrame(annual)
    yearly.to_csv(root/'yearly.csv',index=False)
    books.to_csv(root/'accounts.csv',index=False)
    stats=[]
    for stage in STAGES:
        base=logs[stage,S0,E0]
        matrix=np.stack([(logs[stage,S0,code]-base).to_numpy() for code in variants],axis=1)
        detail=comparisons(matrix,base.index.year.to_numpy(),variants,
                 {'hac_lag':20,'blocks':[20],'stationary_draws':2000,'seed':20261216})
        stats.extend(dict(stage=stage,**entry) for entry in detail)
    stats=pd.DataFrame(stats).rename(columns={'field':'code'})
    stats.to_csv(root/'paired_statistics.csv',index=False)
    candidates=screen(books,yearly)
    for stage,prefix in ((FIRST,''),(SECOND,'check_')):
        frame=stats.loc[stats.stage==stage,['code','p_hac','p_holm','bp_per_day','ci_low_bp','ci_high_bp']]
        frame=frame.set_index('code').add_prefix(prefix)
        candidates=candidates.join(frame,on='code',validate='one_to_one')
    candidates.to_csv(root/'ranking.csv',index=False)
    fits={p.name:sha256_file(p) for p in (root/'private/fits').glob('*.json')}
    identity={'design_sha256':sha256_file(root/'design.json'),'fit_manifest_sha256':digest(fits),
              'engine_sha256':sha256_file(repo/'core/local_executor.py'),'version':design['version'],
              'model_count':sum(len(read(root/'private/fits'/p)['models']) for p in fits),
              'variants':len(variants),'verified_ledgers':len(books),'reused_baselines':8,
              'python':platform.python_version(),'pandas':pd.__version__,'xgboost':xgboost.__version__,
              'zyquant':zyquant.__version__,'numpy':np.__version__,
              'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()}
    write_json(root/'verification.json',identity)
    print(identity,flush=True)
    print(candidates[['code','positive_years','S0_pp','S2_pp','dd_pp','check_S0_pp','check_S2_pp','p_holm']].head(10).to_string(index=False))
