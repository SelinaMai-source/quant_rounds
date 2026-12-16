"""Export aggregate results only after reconciling screening, reset accounts and receipts."""
from run_round38 import REPO,ROOT,read,pd
from core.round37_core_pool.results import E0,FIRST,SECOND,S0,STRESS
from core.round38_factor_v3.history import sha256_file
from pathlib import Path
from shutil import copyfile
import json
import numpy as np

EXT=ROOT.parent/'round38_factor_v3_extension'
DEST=REPO/'result/round38_factor_v3'
COMMON=['accounts.csv','design.json','ranking.csv','yearly.csv','changes.csv','verification.json','paired_statistics.csv']
EXTRA=['ic.csv','ic_by_year.csv','rank_correlation.csv','neighbors.csv','coverage.csv','cross_period_ic.csv',
       'coefficients.csv','ten_adaptive.csv','five_adaptive.csv','sources.json','recipes.json','market_check.json',
       'selection.json','joint_ranking.csv','cost_bridge.csv','relative_to_core.csv','neighbor_accounts.csv',
       'reset_summary.csv','reset_yearly.csv','boundary.csv','boundary_account.csv','boundary_design.json']

def main():
    dest=DEST
    (dest/'extension').mkdir(parents=True,exist_ok=True)
    for source,path in [(ROOT,dest),(EXT,dest/'extension')]:
        for name in COMMON+(EXTRA if source==ROOT else []):
            assert not (source/name).is_symlink()
            copyfile(source/name,path/name)
        verified=read(source/'verification.json')
        assert verified['design_sha256']==sha256_file(source/'design.json')
        assert len(pd.read_csv(source/'accounts.csv'))==verified['verified_ledgers']
    ranking=pd.read_csv(dest/'joint_ranking.csv')
    reset=pd.read_csv(dest/'reset_summary.csv')
    assert set(ranking.loc[ranking.screen_pass,'code'])|{E0}==set(reset.code)
    assert len(pd.read_csv(dest/'reset_yearly.csv'))==len(reset)*9
    assert len(pd.read_csv(dest/'boundary_account.csv'))==16
    books=pd.concat([pd.read_csv(p/'accounts.csv') for p in [dest,dest/'extension']])
    unique=books.drop_duplicates(['code','stage','fee'])
    screen=ranking.loc[ranking.screen_pass].merge(reset,on='code',suffixes=('','_reset'),validate='one_to_one')
    for label,fee in [('normal',S0),('20bp',STRESS)]:
        data=unique.loc[unique.stage.eq(SECOND)&unique.fee.eq(fee)].set_index('code')
        screen['diagnostic_return_pct_'+label]=100*screen.code.map(data.net_return)
        screen['diagnostic_path_'+label]=screen.code.map(data.nav_sha).str[:16]
        np.testing.assert_allclose(screen['diagnostic_return_pct_'+label]-100*data.loc[E0,'net_return'],
                                    screen['check_'+fee[:2]+'_pp'],atol=1e-9)
    changes=pd.read_csv(dest/'cost_bridge.csv')
    screen=screen.merge(changes.loc[changes.stage.eq(SECOND)&changes.fee.eq(S0),
                            ['code','ordered_changes','set_changes','allocation_changes','change_cost']],
                         on='code',validate='one_to_one')
    screen.to_csv(dest/'screen_and_resets.csv',index=False)
    sig=pd.read_csv(dest/'cross_period_ic.csv')
    sig=sig.loc[sig.diagnostic_positive & sig.screen_consistent].copy()
    for method in ['add','resid']:
        key=method+'_'+sig.factor+'_'+sig['head']
        values=ranking.set_index('code').loc[key,['positive_years','check_S0_pp','screen_pass','robust_diagnostic']]
        for name in values:
            sig[method+'_'+name]=values[name].to_numpy()
    sig.to_csv(dest/'signal_account_comparison.csv',index=False)
    print('screen',len(screen),'both',screen.robust_diagnostic.sum(),'clear at 20bp',sum((screen.diagnostic_return_pct_20bp>0)&screen.robust_diagnostic))
    print('signals with direct or projected pass',int((sig.add_robust_diagnostic|sig.resid_robust_diagnostic).sum()))
    print(screen.loc[screen.robust_diagnostic,['code','diagnostic_return_pct_normal','diagnostic_return_pct_20bp',
          'set_changes','years_ahead','years_behind','median_pp_reset']].round(4).to_string(index=False))
    manifest={str(f.relative_to(dest)):sha256_file(f) for f in sorted(dest.rglob('*'))
              if f.is_file() and f.suffix in ('.csv','.json') and f.name!='sha256.json'}
    (dest/'sha256.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')

if __name__=='__main__':
    main()
