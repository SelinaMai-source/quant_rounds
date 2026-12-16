"""Post-screen coverage check on every remaining signal without inspecting additional cutoffs."""
from run_round38 import ROOT,REPO,OLD,HEADS,BASE,KEYS,pd,read,panel,run

EXT=ROOT.parent/'round38_factor_v3_extension'

def supplement():
    data=panel()
    rows=read(ROOT/'selection.json')
    rest=sorted(set(data)-set(rows['singles']))
    assert len(rest)+len(rows['singles'])==len(data.columns)
    configs={}
    overlay={}
    for i,h in enumerate(HEADS):
        base=pd.read_parquet(OLD/f'private/scopes/{h.name}_base.parquet')
        fc=pd.read_parquet(ROOT/f'private/{h.name}_forecast.parquet')
        for name in rest:
            delta=fc[KEYS+[name]].rename(columns={'trade_date':'signal_date'})
            result=base.merge(delta,on=['signal_date','instrument_id'],how='left',validate='one_to_one')
            result['score']+=result.pop(name).fillna(0.)
            overlay[i,('resid_'+name,)]=result
    for name in rest:
        for mode in ['five','ten','both']:
            for family in ('add','resid'):
                tag=family+'_'+name
                configs[tag+'_'+mode]=tuple(
                    ((fields+(name,)) if family=='add' else (tag,)) if mode in ('both',h.name) else fields
                    for h,fields in zip(HEADS,BASE,strict=True))
    run(REPO,EXT,configs,data,overlay,workers=17)

if __name__=='__main__':
    supplement()
