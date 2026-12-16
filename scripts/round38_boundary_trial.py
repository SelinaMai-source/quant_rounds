"""Single post-hoc diagnostic on the second/third rank decision. No parameter search."""
from run_round38 import ROOT,OLD,pd,read
from core.round37_core_pool.experiment import E0,STAGES,COSTS,S0,THRESHOLDS,PRIMARY,auction_and_style,scale,run_books,bound_book,sha256_file,frame_digest,digest,freeze
from core.round37_core_pool.results import metrics
from reset_years import STAGES as RESET,PARITY
import numpy as np

def main():
    evidence=pd.read_csv(ROOT/'boundary.csv')
    selected=evidence.query("period=='screen' and p_holm < .05 and years_above_half == 8")
    assert selected[['head','factor']].values.tolist()==[['five','premium_p5']]
    code='boundary_premium_p5_five'
    freeze(ROOT/'boundary_design.json',{'classification':'post-hoc diagnostic',
           'selector':'screen Holm < 0.05 and above half agreement in each screen year',
           'code':code,'rule':'swap ranks two and three only when the third has the larger causal correction'})
    alpha=pd.read_parquet(OLD/f'private/strategies/{E0}/pre_risk_fused.parquet').reset_index(drop=True)
    fc=pd.read_parquet(ROOT/'private/five_forecast.parquet').rename(columns={'trade_date':'signal_date'})
    work=alpha.merge(fc[['signal_date','instrument_id','premium_p5']],on=['signal_date','instrument_id'],
                     how='left',validate='one_to_one')
    assert work.premium_p5.notna().all()
    rank=work.groupby('signal_date').cumcount()+1
    delta=work.loc[rank.eq(2)|rank.eq(3),'premium_p5'].groupby(work.signal_date).diff()
    move=rank.eq(3)&delta.gt(0)
    order=rank.copy()
    order.loc[move]=2
    order.loc[move.shift(-1,fill_value=False)]=3
    work['score']=1.0/order.astype(float)
    new=work.drop(columns='premium_p5').sort_values(['signal_date','score'],ascending=[True,False]).reset_index(drop=True)
    assert (new.groupby('signal_date').first().instrument_id==alpha.groupby('signal_date').first().instrument_id).all()
    signals,state,rules=scale(new,pd.read_parquet(ROOT/'data/context.parquet'),
                      auction_and_style(pd.read_parquet(ROOT/'data/risk_panel.parquet')),frozen=True)
    assert (rules['style_low_threshold'],rules['auction_high_threshold'])==THRESHOLDS
    meta=read(ROOT/'audit/baseline_signal_manifest.json')
    plans={code:(signals,meta|{'model_identity':digest([code,frame_digest(new)]),
                     'risk_state_sha256':frame_digest(state),'risk_mode':PRIMARY})}
    stages={'boundary_'+k:v for k,v in STAGES.items()}|{k:v for k,v in RESET.items() if k!=PARITY}
    fees={stage:{fee:[code] for fee in (COSTS if stage.startswith('boundary_') else [S0])} for stage in stages}
    run_books(ROOT,stages,plans,fees,8,True)
    rows=[]
    for stage,(a,b) in stages.items():
        for fee in fees[stage]:
            dest=ROOT/stage/'books'/fee/code
            base=(OLD if stage.startswith('boundary_') else ROOT)/stage.removeprefix('boundary_')/'books'/fee/E0
            for p in [dest,base]:
                bound_book(p,version=meta['data_version'],fee=fee)
            out,ref=[metrics(p)[1] for p in [dest,base]]
            rows.append(dict(code=code,stage=stage,fee=fee,swaps_before_risk=int((move&work.signal_date.between(a,b)).sum()),
                net_return=out['net_return'],excess_pp=100*(out['net_return']-ref['net_return']),
                delta_cny=out['nav']-ref['nav'],dd_pp=100*(out['mdd']-ref['mdd']),
                cost_change=out['cost']-ref['cost'],summary_sha=sha256_file(dest/'summary.json')))
    pd.DataFrame(rows).to_csv(ROOT/'boundary_account.csv',index=False)

if __name__=='__main__':
    main()
