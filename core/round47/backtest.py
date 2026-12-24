"""Native R7 execution for every variant including independent yearly starts."""
from design import *
from core.round45 import accounts as book,signals as s7
from core.round46 import signals as s2
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import time
book.OUT=OUT
PLAN=P/'plans'
def file(tag):
    path=CACHE/(tag+'.parquet')
    if tag in ('hf7','hf2') and not path.exists():path=P/(tag+'.parquet')
    return path
@lru_cache(maxsize=40)
def scores(tag):
    path=file(tag)
    r=n.read(path.with_suffix('.json'))
    n.verify_hash(path,r['score_sha'])
    return pd.read_parquet(path)
def tag(d,h):
    addon=d[h+'_add']
    if d['method']=='ores' or (d['method']=='hres' and h=='five'):addon=d['method']
    return key(h,d[h],addon)
def prepare(d):
    gap,context,shared=INPUTS
    code=d['code']; meth=d['method']
    parents={h:scores(tag(d,h)) for h in HEADS}
    if meth in ['hf7','hf2']:
        blend,c=(s7.blend,'R45_HF_W05') if meth=='hf7' else (s2.blend,'R46_PURE2_HF_W03')
        alpha=blend(REF,parents,HF[meth],c)
    else:
        alpha=n.baseline.fuse(parents['five'],parents['ten'],gap)
    plan,state,rules=n.baseline.scale(alpha,context,shared,frozen=True)
    assert (rules['style_low_threshold'],rules['auction_high_threshold'])==(.32333333333333336,.5993333333333334)
    assert len(alpha)==len(REF)
    top=s7.ranks(alpha)
    assert top.index.equals(TOP.index)
    diff=top.ne(TOP).any(axis=1)
    mult=state.set_index('signal_date').allocation_multiplier
    m=mult.ne(MULT)
    assert m.index.equals(diff.index)
    path=PLAN/(code+'.parquet')
    n.write_parquet(path,plan)
    meta=dict(code=code,sha=n._source_hash(path),alpha=n.frame_digest(alpha),risk=n.frame_digest(state),
              changes1=int(diff[diff.index.year<2026].sum()),changes2=int(diff[diff.index.year==2026].sum()),
              risk1=int(m[m.index.year<2026].sum()),risk2=int(m[m.index.year==2026].sum()))
    return meta

def plans(rows,label,workers):
    global INPUTS,REF,TOP,MULT,HF
    PLAN.mkdir(exist_ok=True)
    INPUTS=n._risk_inputs()
    ref=n._plan(scores(key('five','full')),scores(key('ten','full')),INPUTS)
    for k,frame in ref.items():
        old=pd.read_parquet(n.SOURCE/f'private/strategies/{n.PRIOR}/{k}.parquet',filters=[('signal_date','<',n.CUT)])
        n._same(frame,old)
    REF=ref['pre_risk_fused'];TOP=s7.ranks(REF); MULT=ref['daily_risk'].set_index('signal_date').allocation_multiplier
    HF={h:s7.eligible(REF,scores(h)) for h in ['hf7','hf2']}
    records=[]
    with ProcessPoolExecutor(workers,mp_context=get_context('fork')) as pool:
        for i,meta in enumerate(pool.map(prepare,rows),1):
            records.append(meta)
            if i%20==0 or i==len(rows):print('Risk',i,len(rows),flush=True)
    pd.DataFrame(records).to_csv(OUT/f'plans_{label}.csv',index=False)

def replay(codes,tasks,workers,label):
    index=pd.concat([pd.read_csv(f) for f in OUT.glob('plans_*.csv')]).set_index('code')
    frames={}
    for code in codes:
        f=PLAN/(code+'.parquet')
        n.verify_hash(f,index.at[code,'sha'])
        frames[code]=pd.read_parquet(f)
    print(label,'native',len(frames),len(tasks),flush=True)
    receipts=book.run(frames,tasks,workers)
    pd.DataFrame(receipts).to_csv(OUT/f'receipts_{label}.csv',index=False)
    print('done',label,len(receipts),flush=True)
def run(label,workers):
    rows=design().to_dict('records')
    assert n.read(OUT/'frozen_manifest.json')['plans']==rows
    rows=[d for d in rows if (label=='main')==(d['method'] in PRE)]
    codes=[d['code'] for d in rows]
    assert len(codes)==(264 if label=='main' else 242)
    if not (OUT/f'plans_{label}.csv').exists(): plans(rows,label,workers)
    tasks=[(st,'S0',c) for st in n.STAGES for c in codes]
    replay(codes,tasks,workers,label)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
