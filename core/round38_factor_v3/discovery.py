"""Annual mature-label residual forecasts, no fitting or selection on 2026 outcomes."""
from itertools import combinations
import numpy as np
import pandas as pd
from core.round38_factor_v3.history import OLD,ROOT,KEYS,HEADS,freeze
from core.round37_core_pool.experiment import SIG,BASE,read,write_parquet
from core.round30_r7_v1.baseline import fit_panel
from core.round36_baseline_v1.statistics import hac_p,holm
from core.round38_factor_v3.recipes import recipes

PAIRS={f'{a}_{t}':f'{b}_{t}' for a,b in [('lpi','signed4'),('tsc','hhi')] for t in ['d','pre']}
DS='exhaustion_d'

def panel():
    data=pd.read_parquet(ROOT/'private/extras.parquet').set_index(KEYS)
    # Manually transcribed single-bar proposal, no evaluation of generated source.
    with np.load(ROOT/'private/history.npz') as mat:
        o,h,l,c=[mat[f][:,0] for f in ('open','high','low','close')]
    data[DS]=((c-(h+l)/2)+(o-(h+l)/2))/(np.abs(c)+(h-l)+1e-12)
    return data

def centered(x,days):
    v=x.groupby(days,sort=False).rank(pct=True)
    return (v-v.groupby(days,sort=False).transform('mean')).fillna(0.)

def daily(x,y,days):
    ranked=x.groupby(days).rank()
    a=ranked-ranked.groupby(days).transform('mean')
    # Restrict the label rank to the same observed rows as each factor.
    labels=pd.DataFrame(np.broadcast_to(y.to_numpy()[:,None],x.shape),columns=x.columns,index=x.index)
    labels=labels.where(x.notna()).groupby(days).rank()
    b=labels-labels.groupby(days).transform('mean')
    ss=(a*a).groupby(days).sum()*(b*b).groupby(days).sum()
    return ((a*b).groupby(days).sum()/np.sqrt(ss)).where(x.groupby(days).count()>=3)

def residuals(x,z,f,g,names):
    # Demeaned percentile ranks. Nested linear projections use past observations only.
    beta=np.linalg.lstsq(x,z,rcond=1e-10)[0]
    a,b=z-x@beta,g-f@beta
    for name,control in PAIRS.items():
        i,j=names.index(name),names.index(control)
        slope=a[:,j]@a[:,i]/max(a[:,j]@a[:,j],1e-12)
        a[:,i]-=a[:,j]*slope
        b[:,i]-=b[:,j]*slope
    return a,b

def fold(head,data):
    names=list(data)
    base=pd.read_parquet(OLD/f'private/scopes/{head.name}_base.parquet')
    fits=pd.read_parquet(OLD/f'data/{head.name}_train.parquet')
    candidates=pd.read_parquet(OLD/f'data/{head.name}_candidates.parquet')
    fc=base.rename(columns={'signal_date':'trade_date'}).merge(candidates,on=KEYS,validate='one_to_one')
    assert len(fc)==len(base)
    fields=list(head.features)
    def inputs(u):
        block=u[KEYS+fields].join(data,on=KEYS,validate='one_to_one')
        ranked=centered(block[fields+names],block.trade_date)
        return ranked[fields].to_numpy(),ranked[names].to_numpy(),block[names]
    diagnostics=[]
    forecast=[]
    daily_rows=[]
    for year in range(2018,2027):
        train=fit_panel(head,fits,year)
        assert train[head.label_end_column].max()<pd.Timestamp(year,1,1)
        train=train.loc[train.d1_open_gap.ge(-.01)].reset_index(drop=True)
        test=fc.loc[fc.trade_date.dt.year.eq(year)&fc.d1_open_gap.ge(-.01)].reset_index(drop=True)
        x,z,_=inputs(train)
        f,g,observed=inputs(test)
        y=centered(train[head.target],train.trade_date).to_numpy()
        a,b=residuals(x,z,f,g,names)
        energy=(a*a).sum(0)
        coefs=(a.T@y)/(energy+.01*len(y))
        correction=b*coefs
        correction[observed.isna().to_numpy()]=0.
        # Dynamic bundle built without any screen-period ranking or future labels.
        quality=np.abs(a.T@y)/np.sqrt(energy+1e-12)
        rho=np.corrcoef(a.T)
        chosen=[]
        for j in np.argsort(-quality):
            if all(abs(rho[i,j])<.45 for i in chosen):
                chosen.append(j)
            if len(chosen)==5:
                break
        block=test[KEYS+['score']].copy()
        for k,j in enumerate(chosen):
            diagnostics.append(dict(head=head.name,year=year,position=k+1,factor=names[j],beta=coefs[j],
                maturity=train[head.label_end_column].max(),fit_n=len(train)))
        correction=pd.DataFrame(correction,columns=names)
        correction['adaptive5']=correction.iloc[:,chosen].sum(axis=1)
        forecast.append(pd.concat([block,correction],axis=1))
        cutoff=pd.Timestamp('2025-12-31' if year<2026 else '2026-11-30')
        ok=test[head.label_end_column].le(cutoff)&test[head.target].notna()
        for method,values in [('raw',observed),('partial',pd.DataFrame(b,columns=names).where(observed.notna())),
                              ('oriented',correction.where(correction!=0.))]:
            ic=daily(values.loc[ok],test.loc[ok,head.target],test.loc[ok,'trade_date'])
            ic.index.name='date'
            daily_rows.append(ic.assign(method=method,head=head.name).reset_index())
    return pd.concat(daily_rows,ignore_index=True),pd.DataFrame(diagnostics),pd.concat(forecast,ignore_index=True)

def select(data,stats,corr):
    bank=recipes()|{DS:{'family':'intraday'}}
    mandatory=list(PAIRS)+list(PAIRS.values())+[DS]
    # Each head nominates six independent ideas. Deduplicate near-neighbours first.
    chosen=mandatory.copy()
    order=[]
    for head in ['ten','five']:
        score=stats.query("method=='oriented' and head==@head and period=='screen'").copy()
        score=score.loc[score.days.ge(1000)&score.ic.gt(0)].sort_values(['positive_years','ic','factor'],ascending=[False,False,True])
        used=set()
        for f in score.factor:
            family=bank[f]['family']
            if family in used or f in mandatory or max(abs(corr.loc[f,chosen]))>=.85:
                continue
            if f not in chosen:
                chosen.append(f)
            used.add(family)
            order.append(f)
            if len(used)>=6:
                break
    ranked=list(dict.fromkeys(order+mandatory))
    pairs=[]
    for a in ranked:
        for b in ranked:
            if a!=b and abs(corr.at[a,b])<.4 and bank[a]['family']!=bank[b]['family'] and [b,a] not in pairs:
                pairs.append([a,b])
                break
        if len(pairs)==7:
            break
    triples=[]
    for a,b in pairs:
        for c in ranked:
            if max(abs(corr.at[a,c]),abs(corr.at[b,c]))<.4 and set([a,b,c]) not in [set(x) for x in triples]:
                triples.append([a,b,c])
                break
        if len(triples)==3:
            break
    return {'mandatory':mandatory,'singles':chosen,'combinations':pairs+triples}

def discover():
    data=panel()
    for head in HEADS:
        ic,diag,forecast=fold(head,data)
        write_parquet(ROOT/f'private/{head.name}_ic.parquet',ic)
        write_parquet(ROOT/f'private/{head.name}_forecast.parquet',forecast)
        diag.to_csv(ROOT/f'{head.name}_adaptive.csv',index=False)
        print('folds',head.name,len(forecast),flush=True)
    frames=pd.concat([pd.read_parquet(ROOT/f'private/{h.name}_ic.parquet') for h in HEADS])
    rows=[]
    annual=[]
    for (head,method),df in frames.groupby(['head','method']):
        series=df.set_index('date')[list(data)]
        for period,values in [('screen',series.loc[:'2025']),('diagnostic',series.loc['2026':])]:
            yr=values.groupby(values.index.year).mean()
            for name in data:
                x=values[name].dropna()
                rows.append(dict(head=head,method=method,period=period,factor=name,days=len(x),
                      ic=x.mean(),positive_years=int((yr[name]>0).sum()),negative_years=int((yr[name]<0).sum()),
                      hac_p=hac_p(x.to_numpy(),20)))
                for year,v in yr[name].items():
                    annual.append(dict(head=head,method=method,factor=name,year=year,ic=v))
    stats=pd.DataFrame(rows)
    stats['holm_p']=stats.groupby(['method','period']).hac_p.transform(lambda x:holm(x.fillna(1.).to_numpy()))
    stats.to_csv(ROOT/'ic.csv',index=False)
    pd.DataFrame(annual).to_csv(ROOT/'ic_by_year.csv',index=False)
    keys=pd.read_parquet(OLD/'private/scopes/five_base.parquet').rename(columns={'signal_date':'trade_date'})
    active=keys.loc[keys.trade_date.lt('2026-01-01'),KEYS].merge(
        pd.read_parquet(OLD/'data/five_candidates.parquet',columns=KEYS+list(BASE[0])),on=KEYS,validate='one_to_one')
    active=active.loc[active.d1_open_gap.ge(-.01)].join(data,on=KEYS)
    cols=list(BASE[0])+list(data)
    corr=centered(active[cols],active.trade_date).corr()
    corr.to_csv(ROOT/'rank_correlation.csv')
    pairs=[]
    from core.round36_baseline_v1.prediction import group_correlation
    for name,control in PAIRS.items():
        x=group_correlation(active[name],active[control],active.trade_date,rank=True).dropna()
        pairs.append(dict(factor=name,control=control,mean_daily_rho=x.mean(),median_daily_rho=x.median(),days=len(x)))
    pd.DataFrame(pairs).to_csv(ROOT/'neighbors.csv',index=False)
    decision=select(data,stats,corr)
    freeze(ROOT/'selection.json',decision)
    print(decision,flush=True)

if __name__=='__main__':
    discover()
