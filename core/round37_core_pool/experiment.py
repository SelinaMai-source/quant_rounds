"""Same masks, same Stock execution engine, frozen thresholds, new predictors."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
import pandas as pd
from core.round36_baseline_v1.native import (
    FIELDS,HEADS,SIG,E0,STAGES,COSTS,S0,THRESHOLDS,PRIMARY,sha256_file,digest,read,freeze,
    frame_digest,refit_head,fuse,scale,auction_and_style,write_parquet,write_json,bound_book,run_books)
from coalpha.state import lock

CORE=('d1_open_gap','h4_large_net_to_turnover','g_prim_px_vol_corr','fb_last30_amount_ratio')
GROW=('fb_close_seal_streak_norm','h4_retail_net_to_turnover','g0_amt_vs_5','g1_ret_5',
      'g3_days_since_limit','ind_seal_rate_excess','h5_last_first_limit_value_change_sym',
      'h1_consistent_buy_ratio','h1_last15m_volume_ratio','g0_amount_log')
assert set(CORE+GROW)==set(FIELDS)
BASE=tuple(tuple(h.features) for h in HEADS)

def core_design():
    pools={'k'+str(i):CORE+GROW[:i-4] for i in range(4,14)}
    pools.update({'only_'+field:CORE+(field,) for field in GROW[1:]})
    pools.update({'minus_'+field:tuple(x for x in CORE if x!=field) for field in CORE})
    pools['top5']=CORE[:3]+GROW[:2]
    pools['without_retail']=CORE+(GROW[0],GROW[2])
    spec={}
    for tag,fields in pools.items():
        subset=tuple(tuple(f for f in h.features if f in fields) for h in HEADS)
        for mode,pair in (('five',(subset[0],BASE[1])),('ten',(BASE[0],subset[1])),('both',subset)):
            if pair!=BASE and pair not in spec.values():
                spec[tag+'_'+mode]=pair
    return spec

def prepare(root):
    old=root.parent/'round35_r7_v1'
    src=read(old/'audit/inherited_data.json')
    assert all(sha256_file(old/k)==v for k,v in src['materialized'].items())
    for name in ('data','private/scopes',f'private/strategies/{E0}','audit/inherited_data.json',
                 'audit/preregistration.json','audit/baseline_signal_manifest.json'):
        dest=root/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            dest.symlink_to((old/name).resolve(),target_is_directory=(old/name).is_dir())
        assert dest.resolve()==(old/name).resolve()
    for h in HEADS:
        f=root/f'private/scopes/{h.name}_base.parquet'
        assert sha256_file(f)==src['baseline_scopes'][f.name]
    for stage in STAGES:
        for fee in COSTS:
            f=old/stage/'books'/fee/E0
            rec=bound_book(f,version=src['data_version'],fee=fee)
            assert rec['books']['nav.parquet']['sha256']==read(old/'audit/e0_parity.json')[stage+'/'+fee]['nav_sha256']
    return src['data_version']

EXTRA=None
def fit(repo,root,request):
    i,fields=request
    h=HEADS[i]
    key=digest([h.name,fields])[:20]
    add={x:EXTRA[x] for x in fields if x not in h.features}
    frame,meta=refit_head(repo,root,h,[x for x in fields if x in h.features],add,key,2018,2026,
                          evaluation_labels=False)
    assert len(meta)==45
    write_json(root/f'private/fits/{key}.json',{'models':meta,'scores':frame_digest(frame)})
    print('fit',h.name,key,flush=True)
    return request,frame

def top(a):
    return a.groupby('signal_date',sort=False).head(2).groupby('signal_date').instrument_id.agg(tuple)

def run(repo,root,spec,extra=None,overlay=None,workers=14):
    global EXTRA
    EXTRA=extra
    overlay=overlay or {}
    with lock(root/'private/run.lock'):
        version=prepare(root)
        policy={'pairs':spec,'version':version,'fees':list(COSTS),'years':STAGES,
                'overlay':{digest(k):frame_digest(v) for k,v in overlay.items()},
                'extra':frame_digest(extra.reset_index()) if extra is not None else None,
                'screen':'2018-25, positive excess in >=6 years, positive S0/S2 terminal excess, MDD <= E0 + 3pp',
                'diagnostic':'2026 S0 and S2 positive excess, no tuning',
                'multiple':'two-sided HAC20 Holm within round, 2000 stationary draws by year'}
        freeze(root/'design.json',policy)
        base={(i,BASE[i]):pd.read_parquet(root/f'private/scopes/{h.name}_base.parquet') for i,h in enumerate(HEADS)}
        forecasts=base|overlay
        requests=sorted({(i,v) for pair in spec.values() for i,v in enumerate(pair)}-set(forecasts))
        print('planned',len(spec),'configurations',len(requests),'refits',flush=True)
        if requests:
            with ProcessPoolExecutor(workers,mp_context=get_context('fork')) as pool:
                forecasts.update(pool.map(partial(fit,repo,root),requests))
        market=pd.read_parquet(root/'data/context.parquet')
        panel=pd.read_parquet(root/'data/risk_panel.parquet')
        shared=auction_and_style(panel)
        manifest=read(root/'audit/baseline_signal_manifest.json')
        plans={}
        changes=[]
        global RISK_ARGS
        RISK_ARGS=(forecasts,panel,market,shared,manifest)
        alpha,state,signals=blend(BASE)
        for frame,file in [(alpha,'pre_risk_fused'),(state,'daily_risk'),(signals,'signals')]:
            pd.testing.assert_frame_equal(frame,pd.read_parquet(root/f'private/strategies/{E0}/{file}.parquet'),check_exact=True)
        RISK_ARGS+=(top(alpha),state.set_index('signal_date').allocation_multiplier)
        with ProcessPoolExecutor(workers,mp_context=get_context('fork')) as pool:
            for code,value,rows in pool.map(state_plan,spec.items()):
                plans[code]=value
                changes.extend(rows)
        RISK_ARGS=None
        pd.DataFrame(changes).to_csv(root/'changes.csv',index=False)
        print('native books',len(plans)*len(COSTS)*len(STAGES),flush=True)
        run_books(root,STAGES,plans,{stage:{fee:list(plans) for fee in COSTS} for stage in STAGES},workers,True)
        print('books finished',flush=True)


RISK_ARGS=None
def blend(pair):
    forecasts,panel,market,shared=RISK_ARGS[:4]
    alpha=fuse(*(forecasts[i,v] for i,v in enumerate(pair)),panel[SIG+['d1_open_gap']])
    signals,state,rules=scale(alpha,market,shared,frozen=True)
    assert (rules['style_low_threshold'],rules['auction_high_threshold'])==THRESHOLDS
    return alpha,state,signals

def state_plan(item):
    code,pair=item
    manifest,ref,risk0=RISK_ARGS[4:]
    changes=[]
    alpha,state,signals=blend(pair)
    now=top(alpha)
    risk=state.set_index('signal_date').allocation_multiplier
    assert ref.index.equals(now.index) and risk0.index.equals(risk.index)
    for stage,(a,b) in STAGES.items():
        changes.append(dict(code=code,stage=stage,eligible_days=len(ref.loc[a:b]),
            ordered_changes=int((ref!=now).loc[a:b].sum()),
            set_changes=int((ref.map(frozenset)!=now.map(frozenset)).loc[a:b].sum()),
            allocation_changes=int((risk0!=risk).loc[a:b].sum())))
    value=(signals,manifest|{'model_identity':digest([pair,frame_digest(alpha)]),
             'risk_state_sha256':frame_digest(state),'risk_mode':PRIMARY})
    return code,value,changes
