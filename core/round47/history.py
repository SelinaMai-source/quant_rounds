"""Reconcile all baseline, deletion and published candidate ledgers at identical dates."""
import re
from design import *
from core.round44 import stats
from core.round46 import history as old
from concurrent.futures import ThreadPoolExecutor
import time
PREV={'full_ores':'RESID_LINEAR','full_hf7':'R45_HF_W05','full_hf2':'R46_PURE2_HF_W03',
      'full_hres':'scaled_hhi_pre_five','full_turn5':'add_turn_p5_five','R7_REF':'R7_REF'}
paths={36:'round36_baseline_v1_factor_audit',37:'round37_core_pool',38:'round38_factor_v3',39:'round39_style_selection'}
decode={'F':'five','T':'ten','B':'both'}
fee=n.FEES['S0']
def archive(stage,code):
    d=TABLE.loc[code]; phase=old.PHASES[stage][0] if stage in old.PHASES else stage
    if code in ('R7_REF','full_ores','full_hf7','full_hf2'):
        base=REPO.parent/'round46_r7_v1_clean_candidates/result/round46' if code=='full_hf2' else REPO.parent/'round45_r7_v1_null_audit_and_hf_head/result/round45'
        f=base/'private/accounts'/stage/'books'/fee/PREV[code]
    elif code in PREV:
        base='round38_factor_v3_extension' if code=='full_turn5' and stage in old.PHASES else paths[38]
        f=PROJ/'result'/base/phase/'books'/fee/PREV[code]
    elif d.removed=='k6':
        f=PROJ/'result'/paths[37]/phase/'books'/fee/('k6_'+decode[d['mode']])
    else:
        f=PROJ/'result'/paths[36]/phase/'books'/fee/(decode[d['mode']]+'_drop_'+d.removed+'__POLICY_RECOMPUTED')
    return f

TABLE=design().set_index('code')
def readold(f):
    record=n.read(f/'summary.json')
    assert record['status']=='COMPLETE'
    src=f/'nav.parquet'
    n.verify_hash(src,record['books']['nav.parquet']['sha256'])
    return pd.read_parquet(src,columns=['trade_date','total_asset','daily_return'],filters=[('trade_date','<=',n.CUT)])
def compare(job):
    stage,code=job
    f=archive(stage,code)
    prev=readold(f)
    current=pd.read_parquet(P/f'accounts/daily/{stage}/S0/{code}.parquet',columns=list(prev))
    err=np.max(np.abs(prev.total_asset.to_numpy()-current.total_asset.to_numpy()))
    n._same(prev,current)
    return dict(code=code,stage=stage,days=len(current),max_diff=err,source=re.search(r'round(\d+)', str(f.relative_to(PROJ))).expand(r'R\1/') + f.name,sha=n._source_hash(f/'nav.parquet'))
def verify(resets=False):
    jobs=[(stage,c) for c,r in TABLE.iterrows() if c in PREV or r.kind=='drop'
          for stage in n.STAGES if (stage not in old.PHASES and resets and c in PREV) or (stage in old.PHASES and not resets)]
    with ThreadPoolExecutor(4) as pool:
        frame=pd.DataFrame(pool.map(compare,jobs))
    print('exact',len(frame),frame.max_diff.max())
    frame.to_csv(OUT/('verified_resets.csv' if resets else 'verified_history.csv'),index=False)
def past(code,rd):
    cf=PROJ/'result'/paths[rd]
    data=dict(round=rd,code=code)
    for st,(folder,cut) in old.PHASES.items():
        y=readold(cf/folder/'books'/fee/code)
        a=old._performance(y,pd.DatetimeIndex(y.trade_date))
        if st=='stage1': data.update(sharpe=a['sharpe'],cagr=a['cagr'],maxdd=-a['max_dd'])
        else:
            assert y.trade_date.max()==n.CUT and len(y)==134
            data.update(return26=a['net_return'])
    return data
def previous():
    rows=[]
    for rd in [37,38,39]:
        codes=sorted([p.name for p in (PROJ/'result'/paths[rd]/old.PHASES['stage1'][0]/'books'/fee).iterdir() if p.is_dir() and (rd!=38 or p.name.startswith('small_')) and p.name!='R34_E0_R7V1'])
        assert len(codes)=={37:72,38:42,39:42}[rd]
        with ThreadPoolExecutor(4) as pool:rows.extend(pool.map(lambda c:past(c,rd),codes))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'earlier.csv',index=False)
    print(df.groupby('round').agg({'code':'count','sharpe':'max','cagr':'max','return26':'max'}))
if __name__=='__main__':
    if 'older' in sys.argv: previous()
    if 'phase' in sys.argv:verify()
    if 'resets' in sys.argv:verify(True)
