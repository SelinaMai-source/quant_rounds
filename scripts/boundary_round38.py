"""Do correlations hold near the actual second / third place decision?"""
from run_round38 import ROOT,OLD,HEADS,KEYS,pd,panel
from core.round37_core_pool.experiment import E0
from core.round36_baseline_v1.statistics import hac_p,holm
import numpy as np

def boundary():
    labels=list(panel())
    source=OLD/'private/strategies'/E0
    pre=pd.read_parquet(source/'pre_risk_fused.parquet')
    risk=pd.read_parquet(source/'daily_risk.parquet')
    live=pre.loc[pre.signal_date.isin(risk.loc[risk.allocation_multiplier.gt(0),'signal_date'])].copy()
    live['pos']=live.groupby('signal_date').cumcount()+1
    active=live.loc[live.pos.isin([2,3])].rename(columns={'signal_date':'trade_date'})
    rows=[]
    for h in HEADS:
        fc=pd.read_parquet(ROOT/f'private/{h.name}_forecast.parquet')
        y=pd.read_parquet(OLD/f'data/{h.name}_candidates.parquet',columns=KEYS+[h.target,h.label_end_column])
        b=active[KEYS+['pos']].merge(fc,on=KEYS,validate='one_to_one').merge(y,on=KEYS,validate='one_to_one')
        for period,start,end in [('screen','2018-01-01','2025-12-31'),('diagnostic','2026-01-01','2026-11-30')]:
            sample=b.loc[b.trade_date.between(start,end)&b[h.label_end_column].le(end)&b[h.target].notna()]
            data=sample.set_index('trade_date')
            high,low=[data.loc[data.pos.eq(k),labels+[h.target]] for k in (2,3)]
            difference=(high-low).dropna(subset=[h.target]).sort_index()
            for key in labels:
                valid=difference.loc[difference[key].ne(0)&difference[h.target].ne(0)]
                wins=(valid[key]*valid[h.target]>0).astype(float)
                score=wins-.5
                rows.append(dict(period=period,head=h.name,factor=key,non_tied_pairs=len(valid),
                    concordance=wins.mean(),years_above_half=int((wins.groupby(wins.index.year).mean()>.5).sum()),
                    p_hac=hac_p(score.to_numpy(),20)))
    detail=pd.DataFrame(rows)
    detail['p_holm']=detail.groupby('period').p_hac.transform(lambda x:holm(x.fillna(1.).to_numpy()))
    detail.to_csv(ROOT/'boundary.csv',index=False)
    print(detail.groupby('period').p_holm.min())

if __name__=='__main__':
    boundary()
