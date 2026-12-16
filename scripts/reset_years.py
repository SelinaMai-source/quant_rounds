"""Restart January cash and positions to distinguish compounding from repeated effects."""
from pathlib import Path
import time
import numpy as np
from run_round38 import ROOT,OLD,read,pd
from core.round37_core_pool.experiment import E0,run_books,frame_digest,digest,bound_book,sha256_file,freeze
from core.round37_core_pool.results import FIRST,S0,STRESS,metrics

EXT=ROOT.parent/'round38_factor_v3_extension'
PARITY='reset_control_full_screen'
STAGES={PARITY:('2018-01-01','2025-12-31')}|{f'reset_{y}':(f'{y}-01-01',f'{y}-12-31') for y in range(2018,2026)}

def path(root,code,stage=FIRST,fee=S0):
    return root/stage/'books'/fee/code

def early_pass(root):
    codes=read(root/'design.json')['pairs']
    base=read(path(OLD,E0)/'summary.json')
    stress=read(path(OLD,E0,fee=STRESS)/'summary.json')
    nav=pd.read_parquet(path(OLD,E0)/'nav.parquet')
    def annual(d):
        return np.expm1(np.log1p(d.daily_return.fillna(0)).groupby(d.trade_date.dt.year).sum())
    ref=annual(nav)
    selected=[]
    for code in codes:
        full=path(root,code)
        stressed=path(root,code,fee=STRESS)
        if not (stressed/'summary.json').exists() or not (full/'summary.json').exists():
            return None
        x=read(full/'summary.json')
        if (x['terminal_nav']>base['terminal_nav'] and base['max_dd']-x['max_dd']<=.03
            and read(stressed/'summary.json')['terminal_nav']>stress['terminal_nav']
            and ((annual(pd.read_parquet(full/'nav.parquet'))-ref)>1e-11).sum()>=6):
            selected.append(code)
    return sorted(selected)

def replay(source,codes):
    plans={}
    meta=read(ROOT/'audit/baseline_signal_manifest.json')
    for code in codes:
        folder=path(OLD if code==E0 else source,code)
        original=bound_book(folder,version=meta['data_version'],fee=S0)
        signals=pd.read_parquet(folder/'plans.parquet').drop(columns='selection_rank').reset_index(drop=True)
        plans[code]=(signals,meta|{'model_identity':digest([original['book_key'],frame_digest(signals)]),
                                   'risk_mode':'FROZEN_ORIGINAL_PLAN'})
    if not plans:
        return
    run_books(ROOT,STAGES,plans,{k:{S0:codes} for k in STAGES},12,True)
    for code in codes:
        original=path(OLD if code==E0 else source,code)
        rec=path(ROOT,code,PARITY)
        bound_book(rec,version=meta['data_version'],fee=S0)
        for name in ['nav','trades','costs','positions','terminal']:
            a,b=[pd.read_parquet(p/(name+'.parquet')).reset_index(drop=True) for p in [original,rec]]
            pd.testing.assert_frame_equal(a,b,check_exact=True)
    print('parity',len(plans),flush=True)

def keyset(folder):
    p=pd.read_parquet(folder/'plans.parquet').sort_values(['signal_date','selection_rank'])
    return p.groupby('signal_date').instrument_id.agg(tuple)

def summarize(codes):
    version=read(ROOT/'audit/inherited_data.json')['data_version']
    report=[]
    for stage in STAGES:
        ref=path(ROOT,E0,stage)
        refset=keyset(ref)
        net=read(ref/'summary.json')['total_return']
        for code in codes:
            folder=path(ROOT,code,stage)
            row=bound_book(folder,version=version,fee=S0)
            keys=keyset(folder)
            union=keys.index.union(refset.index)
            diffs=sum(keys.get(day,())!=refset.get(day,()) for day in union)
            if not diffs:
                assert abs(row['total_return']-net)<1e-10
            report.append(dict(stage=stage,code=code,ordered_active_changes=diffs,
                net_return=row['total_return'],baseline_return=net,excess_pp=100*(row['total_return']-net),
                mdd=-row['max_dd'],book_sha=sha256_file(folder/'summary.json')))
    d=pd.DataFrame(report)
    d.to_csv(ROOT/'reset_yearly.csv',index=False)
    r=d.loc[d.stage!=PARITY].groupby('code').agg(active_changes=('ordered_active_changes','sum'),
        years_changed=('ordered_active_changes',lambda x:int((x>0).sum())),
        years_ahead=('excess_pp',lambda x:int((x>1e-9).sum())),years_behind=('excess_pp',lambda x:int((x< -1e-9).sum())),
        worst_pp=('excess_pp','min'),median_pp=('excess_pp','median'),best_pp=('excess_pp','max'))
    r.to_csv(ROOT/'reset_summary.csv')
    print(r.nlargest(5,'years_ahead'))

if __name__=='__main__':
    initial=[E0]+early_pass(ROOT)
    replay(ROOT,initial)
    summarize(initial)
    while (extension:=early_pass(EXT)) is None:
        time.sleep(15)
    replay(EXT,extension)
    summarize(initial+extension)
