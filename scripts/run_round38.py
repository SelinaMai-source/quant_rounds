"""Run daily signal research in the Round38 worktree."""
from pathlib import Path
import sys
REPO=Path(__file__).resolve().parents[1]
PROJECT=REPO.parents[1]
sys.path[:0]=[str(REPO),str(REPO/"src"),str(PROJECT/"CoAlpha/.local/public-factor-v2/src")]
from core.round38_factor_v3.discovery import ROOT,OLD,read,HEADS,BASE,KEYS,DS,panel,discover
from core.round37_core_pool.experiment import run,CORE,GROW
import pandas as pd

def build():
    decision=read(ROOT/'selection.json')
    profile={k:[k] for k in decision['singles']}
    profile.update({f'combo{i+1:02}':f for i,f in enumerate(decision['combinations'])})
    pairs={}
    overlay={}
    def append(tag,configs):
        a,b=configs
        for mode,pair in [('five',(a,BASE[1])),('ten',(BASE[0],b)),('both',(a,b))]:
            pairs[tag+'_'+mode]=pair
    for tag,members in profile.items():
        append('add_'+tag,tuple(x+tuple(members) for x in BASE))
        if tag.startswith('combo') or tag in (DS,'range_p60','tsc_pre','lpi_pre'):
            append('small_'+tag,tuple(tuple(k for k in fields if k in CORE+GROW[:2])+tuple(members) for fields in BASE))
    for i,h in enumerate(HEADS):
        base=pd.read_parquet(OLD/f'private/scopes/{h.name}_base.parquet')
        forecast=pd.read_parquet(ROOT/f'private/{h.name}_forecast.parquet')
        for tag,members in (profile|{'adaptive5':['adaptive5']}).items():
            value=forecast[members].sum(axis=1)
            for style in (['resid','scaled'] if tag in decision['mandatory']+['adaptive5'] else ['resid']):
                delta=value.copy()
                if style=='scaled':
                    s=delta.groupby(forecast.trade_date).transform('std')
                    delta=(.02*delta/s.where(s>1e-8)).fillna(0).clip(-.06,.06)
                keys=forecast[KEYS].assign(delta=delta).rename(columns={'trade_date':'signal_date'})
                result=base.merge(keys,on=['signal_date','instrument_id'],how='left',validate='one_to_one')
                result['score']+=result.pop('delta').fillna(0.)
                name=style+'_'+tag
                overlay[i,(name,)]=result
                if i==0:
                    append(name,((name,),(name,)))
    return pairs,overlay

if __name__=='__main__':
    if not (ROOT/'sources.json').exists():
        from core.round38_factor_v3.history import recover
        recover()
    if not (ROOT/'private/extras.parquet').exists():
        from core.round38_factor_v3.panel import build as calculate
        calculate()
    discover()
    configs,overlay=build()
    run(REPO,ROOT,configs,panel(),overlay,workers=21)
