"""Audit coverage, archive agreement, coefficient variation, and the full native family."""
from run_round38 import REPO,ROOT,PROJECT,OLD,BASE,HEADS,panel,KEYS,read,pd,DS
from core.round38_factor_v3.discovery import PAIRS,residuals,centered
from core.round38_factor_v3.history import sha256_file
from core.round30_r7_v1.baseline import fit_panel
from core.round36_baseline_v1.statistics import holm
from core.round37_core_pool.results import E0,FIRST,SECOND,S0,STRESS
import argparse
import json
import numpy as np

EXT=ROOT.parent/'round38_factor_v3_extension'

def audit_inputs():
    data=panel()
    bank=read(ROOT/'recipes.json')
    assert len(data.columns)==len(bank)+1==67
    assert data.index.is_unique
    year=data.index.get_level_values('trade_date').year
    coverage=data.notna().groupby(year).mean().T
    coverage.to_csv(ROOT/'coverage.csv')
    receipts=[]
    for h in HEADS:
        fits=pd.read_parquet(OLD/f'data/{h.name}_train.parquet')
        fc=pd.read_parquet(ROOT/f'private/{h.name}_forecast.parquet')
        candidates=pd.read_parquet(OLD/f'data/{h.name}_candidates.parquet')
        fields=list(h.features)
        names=list(data)
        def block(u):
            complete=u[KEYS+fields].join(data,on=KEYS,validate='one_to_one')
            ranks=centered(complete[fields+names],complete.trade_date)
            return ranks[fields].to_numpy(),ranks[names].to_numpy(),complete[names].isna()
        for y in range(2018,2027):
            fit=fit_panel(h,fits,y).query('d1_open_gap >= -0.01').reset_index(drop=True)
            assert fit[h.label_end_column].max()<pd.Timestamp(y,1,1)
            ref=fc.loc[fc.trade_date.dt.year.eq(y)].reset_index(drop=True)
            # Never read test returns for these checks.
            test=ref[KEYS].merge(candidates[KEYS+fields],on=KEYS,how='left',validate='one_to_one')
            x,z,_=block(fit)
            f,g,na=block(test)
            a,b=residuals(x,z,f,g,names)
            assert np.max(abs(x.T@a))<1e-6
            for key,control in PAIRS.items():
                assert abs(a[:,names.index(key)]@a[:,names.index(control)])<1e-6
            target=centered(fit[h.target],fit.trade_date)
            slopes=(a.T@target.to_numpy())/((a*a).sum(0)+.01*len(fit))
            correction=b*slopes
            correction[na.to_numpy()]=0.
            np.testing.assert_allclose(correction,ref[names].to_numpy(),atol=1e-10,rtol=1e-8)
            for j,name in enumerate(names):
                receipts.append(dict(head=h.name,factor=name,year=y,beta=slopes[j],fit_rows=len(fit),
                    mature_through=str(fit[h.label_end_column].max().date()),test_rows=len(ref),
                    residual_sd=a[:,j].std(),delta_sd=correction[:,j].std()))
    slopes=pd.DataFrame(receipts)
    slopes.to_csv(ROOT/'coefficients.csv',index=False)
    rows=pd.read_csv(ROOT/'ic.csv')
    def extract(period,method):
        block=rows.loc[rows.period.eq(period)&rows.method.eq(method)]
        return block.set_index(['head','factor'])[['ic','positive_years','negative_years','days','holm_p']].add_prefix(period+'_'+method+'_')
    report=pd.concat([extract(p,m) for p in ('screen','diagnostic') for m in ('raw','partial','oriented')],axis=1)
    report['positive_fit_betas']=slopes.groupby(['head','factor']).beta.apply(lambda v:int((v>0).sum()))
    report['diagnostic_positive']=report.diagnostic_oriented_ic>0
    report['screen_consistent']=(report.screen_oriented_positive_years>=6)&(report.screen_oriented_ic>0)&(report.screen_oriented_holm_p<.05)
    report.sort_values(['screen_consistent','screen_oriented_positive_years','screen_oriented_ic'],ascending=False).to_csv(ROOT/'cross_period_ic.csv')
    print('signal coverage',coverage.min().min(),'screen-consistent',report.screen_consistent.sum(),
          'also positive in diagnostic',int((report.screen_consistent&report.diagnostic_positive).sum()))
    # The pre-event price band indicators must be unaffected by the current bar.
    with np.load(ROOT/'private/history.npz') as array:
        idx=np.arange(0,len(data),37)
        close,pre,up,lo,t=[array[k][idx] for k in ['close','pre_close','limit_up','limit_down','turnover_rate']]
        for lag,tag in ((0,'d'),(1,'pre')):
            sl=slice(lag,20+lag)
            valid=(lo[:,sl]>0)&(up[:,sl]>lo[:,sl])&(close[:,sl]>=lo[:,sl])&(close[:,sl]<=up[:,sl])
            with np.errstate(divide='ignore',invalid='ignore'):
                r=close[:,sl]/pre[:,sl]-1
                p=(2*close[:,sl]-up[:,sl]-lo[:,sl])/(up[:,sl]-lo[:,sl])
                for name,v in [('lpi',p),('signed4',r)]:
                    n=valid.sum(axis=1)
                    result=np.where(n>=10,-np.where(valid,np.sign(v)*v**4,0.).sum(1)/n,np.nan)
                    np.testing.assert_allclose(data[name+'_'+tag].to_numpy()[idx],result,atol=1e-12,equal_nan=True)
                for name,result in [('tsc',-t[:,sl].max(1)/t[:,sl].mean(1)),
                                    ('hhi',((t[:,sl]/t[:,sl].sum(1)[:,None])**2).sum(1))]:
                    np.testing.assert_allclose(data[name+'_'+tag].to_numpy()[idx],result,atol=1e-9,equal_nan=True)
        op=array['open'][:,0]
        x=(close[:,0]+op[idx]-array['high'][idx,0]-array['low'][idx,0])/(abs(close[:,0])+array['high'][idx,0]-array['low'][idx,0]+1e-12)
        np.testing.assert_allclose(x,data[DS].to_numpy()[idx],atol=1e-12,equal_nan=True)
    print('independent formula checks',len(idx)*9)

def joint():
    def read_both(file):
        return pd.concat([pd.read_csv(path/file).assign(sample=label) for path,label in
                         [(ROOT,'initial'),(EXT,'extension')]],ignore_index=True)
    ranking=read_both('ranking.csv')
    assert len(ranking)==ranking.code.nunique()==537
    required={f'{style}_{name}_{head}' for style in ['add','resid'] for name in panel() for head in ('five','ten','both')}
    assert required.issubset(set(ranking.code)) and len(required)==402
    for prefix in ('','check_'):
        ranking[prefix+'family_holm']=holm(ranking[prefix+'p_hac'].fillna(1.).to_numpy())
    yearly=read_both('yearly.csv')
    s=yearly.query('code!=@E0 and stage==@FIRST and fee==@S0').copy()
    s['log_delta']=np.log1p(s.net_return)-np.log1p(s.ref_return)
    g=s.groupby('code')
    assert (g.size()==8).all()
    ranking['without_best_year_log_pp']=ranking.code.map(100*(g.log_delta.sum()-g.log_delta.max()))
    ranking['profitable_years']=ranking.code.map(g.net_return.apply(lambda x:int((x>0).sum())))
    ranking['all_stress_positive']=ranking[['S0_pp','S1_pp','S2_pp','S3_pp']].min(axis=1)>0
    ranking['robust_diagnostic']=ranking.screen_pass&ranking.check_pass
    ranking['resists_concentration']=ranking.without_best_year_log_pp>0
    ranking=ranking.sort_values(['screen_pass','positive_years','median_pp','S2_pp'],ascending=False)
    accounts=read_both('accounts.csv')
    assert accounts.loc[accounts.code.eq(E0)].groupby(['stage','fee']).book_sha.nunique().eq(1).all()
    accounts=accounts.drop_duplicates(['stage','fee','code'])
    assert len(accounts)==4304

    # Tag distinct realised paths for interpretation. Keep every trial in the Holm denominator.
    from hashlib import sha256
    for label,sample in [('screen',accounts.loc[accounts.stage.eq(FIRST)]),('all',accounts)]:
        identity=sample.sort_values(['stage','fee']).groupby('code').nav_sha.agg(tuple)
        groups=identity.map(lambda x:sha256(''.join(x).encode()).hexdigest()[:16])
        ranking[label+'_path']=ranking.code.map(groups)
        ranking[label+'_duplicate_count']=ranking.code.map(groups.map(groups.value_counts()))-1
        print(label,'unique paths incl. base',groups.nunique())
    ranking.to_csv(ROOT/'joint_ranking.csv',index=False)
    idx=accounts.set_index(['stage','fee','code'])
    pairs=[]
    for name,control in PAIRS.items():
        for mode in ['five','ten','both']:
            for method in ['add','resid','scaled']:
                codes=[method+'_'+x+'_'+mode for x in (name,control)]
                for stage in [FIRST,SECOND]:
                    for fee in (S0,STRESS):
                        v,w=[idx.loc[stage,fee,c] for c in codes]
                        pairs.append(dict(factor=name,control=control,method=method,head=mode,stage=stage,fee=fee,
                            factor_minus_neighbor_pp=(v.net_return-w.net_return)*100,
                            factor_minus_neighbor_cny=v.nav-w.nav,factor_mdd_delta_pp=(v.mdd-w.mdd)*100))
    pd.DataFrame(pairs).to_csv(ROOT/'neighbor_accounts.csv',index=False)
    core=pd.read_csv(ROOT.parent/'round37_core_pool/accounts.csv').set_index(['stage','fee','code'])
    details=[]
    for row in accounts.loc[accounts.code.str.startswith('small_')].itertuples():
        baseline=core.loc[row.stage,row.fee,'k6_'+row.code.split('_')[-1]]
        details.append(dict(stage=row.stage,fee=row.fee,code=row.code,core=baseline.name[-1],
                delta_vs_core_cny=row.nav-baseline.nav,delta_vs_core_pp=100*(row.net_return-baseline.net_return)))
    pd.DataFrame(details).to_csv(ROOT/'relative_to_core.csv',index=False)
    # Pair each outcome with the baseline under exactly the same costs.
    changes=read_both('changes.csv')
    matched=accounts.loc[accounts.code.ne(E0)].merge(accounts.loc[accounts.code.eq(E0)],on=['stage','fee'],suffixes=('','_ref'),validate='many_to_one')
    for key in ('net_profit','gross_profit','cost','turnover','mdd','sharpe','trade_count'):
        matched['change_'+key]=matched[key]-matched[key+'_ref']
    np.testing.assert_allclose(matched.change_gross_profit-matched.change_cost,matched.change_net_profit,atol=1e-6)
    matched=matched.merge(changes,on=['stage','code','sample'],validate='many_to_one')
    cols=['code','stage','fee','sample','eligible_days','ordered_changes','set_changes','allocation_changes']+[k for k in matched if k.startswith('change_')]
    matched[cols].to_csv(ROOT/'cost_bridge.csv',index=False)
    for name,sub in [('all',ranking),('singles',ranking.loc[ranking.code.isin(required)])]:
        print(name,len(sub),int(sub.screen_pass.sum()),int(sub.robust_diagnostic.sum()),
              int(((sub.family_holm<.05)&(sub.S0_pp>0)).sum()),int((sub.S0_pp>0).sum()),sub.positive_years.max())
    print(ranking[['code','positive_years','median_pp','S0_pp','S2_pp','dd_pp','check_S0_pp','check_S2_pp','family_holm']].head(10).to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['inputs','joint'])
    args=parser.parse_args()
    (audit_inputs if args.stage=='inputs' else joint)()
