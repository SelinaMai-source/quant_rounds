"""R47 frozen candidate families. All cut decisions refer to model columns only."""
import os,sys,json
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
PROJ=REPO.parents[1]
sys.path[:0]=[str(REPO),str(REPO/'src')]
import numpy as np
import pandas as pd
import xgboost as xgb
from core.round44 import native as n
from core.round45 import protocol as hp, hf as h7
from core.round46 import hf as h2, hhi
OUT=Path(os.environ.get('ROUND47_OUTPUT', REPO/'result/round47')).resolve()
P=OUT/'private'
CACHE=P/'scores'
PANEL=Path(os.environ['READ_ONLY_PANEL']) if os.getenv('READ_ONLY_PANEL') else None
FIELDS=list(n.HEADS['five'].features)
K6=[FIELDS[i-1] for i in (1,2,3,7,8,14)]
HEADS=['five','ten']
RAW=dict(zip(['open','post','vwap','order','high','ext1','ext2','hhi','turn'],h7.FEATURES+['hhi_pre','turn_p5'],strict=True))
PRE=['drop','ores','hres','turn5','hf7','hf2']
def key(h,mask,add=''):
    return f'{h}_{mask}_{add or "orig"}'
def names(h,mask):
    fields=list(n.HEADS[h].features)
    if mask=='k6': return [x for x in fields if x in K6]
    if mask=='full': return fields
    assert mask in fields
    return [x for x in fields if x!=mask]
def design():
    rows=[]
    def add(mode,mask,meth,add='',direct=False):
        both=mode=='B'
        side=['five','ten'] if both else ['five' if mode=='F' else 'ten']
        masks={h:mask if h in side else 'full' for h in HEADS}
        inc={h:'' for h in HEADS}
        if direct: inc.update(dict.fromkeys(side,add))
        if meth=='turn5': inc['five']='turn'
        group='full' if mask=='full' else mode+('K6' if mask=='k6' else f'{FIELDS.index(mask)+1:02d}')
        code='R7_REF' if group=='full' and meth=='drop' else group+'_'+meth
        rows.append(dict(code=code,group=group,mode=mode if mask!='full' or direct else '-',removed=mask,method=meth,
            five=masks['five'],ten=masks['ten'],five_add=inc['five'],ten_add=inc['ten'],
            core_kept=mask not in K6,kind=('control' if mask=='full' else 'drop' if meth=='drop' else 'direct' if direct else 'candidate')))
    for mask in ['full',*FIELDS,'k6']:
        for mode in ('F','T','B'):
            if mask=='g0_amount_log' and mode!='F': continue
            if mask!='full' or mode=='F':
                for m in PRE: add(mode,mask,m)
            if mask not in K6:
                for a in RAW:
                    if a=='turn' and mode=='F':continue
                    add(mode,mask,'raw'+mode+'_'+a,a,True)
    table=pd.DataFrame(rows)
    assert table.code.is_unique and len(table)==506, len(table)
    return table
def save(file,data):
    file.parent.mkdir(parents=True,exist_ok=True)
    tmp=file.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str)+'\n')
    tmp.replace(file)
def freeze():
    CACHE.mkdir(exist_ok=True,parents=True)
    table=design()
    version=n._check_sources()
    assert n.read(PROJ/'result/round7/conclusion.json')['candidate']==n.CANDIDATE_CODE
    spec=dict(baseline=n.CANDIDATE_CODE,stages=n.STAGES,version=version,seeds=n.SEEDS,K6=K6,raw=RAW,original=n.HEADS['five'].features,
         notes=['Predefined original complete-case keys, mature labels, fixed eligibility and thresholds, recompute daily clean_risk.',
         'Original candidates: opening-count overlay on both matching reduced designs, HHI overlay Five, turnover Five add, HF7 5%, HF2 3%.',
         'Direct swaps on all K6-preserving single deletions and K6-only masks. Append one field to each affected head. Five-only turn already included in turn5.',
         'All histories observed. Compare with R7, corresponding candidate with no drops and deletion alone. S0 with separate yearly cash resets. Stress S2 for all paths with improved stage1 Sharpe + CAGR and higher stage2 return vs R7, plus related controls.',
         'Joint tests across both periods per endpoint. Peer costs and parameter sweeps excluded from selection.'],
         plans=table.to_dict(orient='records'))
    f=OUT/'frozen_manifest.json'
    if f.exists(): assert n.read(f)==json.loads(json.dumps(spec))
    else:save(f,spec)
    table.to_csv(OUT/'registry.csv',index=False)
    print(table.groupby('kind').size(),flush=True)
    return version
def data():
    if PANEL is None:
        raise ValueError("Set READ_ONLY_PANEL to the frozen read-only export directory.")
    raw,sha=hp.panel(PANEL)
    assert sha==n.read(REPO/'result/round45/frozen_manifest.json')['external_sha256']
    f=hhi.ARCHIVE/'extras.parquet'
    n.verify_hash(f,hhi.EXTRAS)
    tmp=pd.read_parquet(f,columns=n.KEYS+['hhi_pre','turn_p5'],filters=[('trade_date','<',n.CUT)]).set_index(n.KEYS)
    return n._validated_panel(raw.join(tmp,how='outer',validate='one_to_one'))
if __name__=='__main__':print(freeze())
