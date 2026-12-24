"""Dispatch the same direct swap registry in two batches to share the native market cache."""
from backtest import *
def dispatch():
    rows=design().to_dict('records')
    assert n.read(OUT/'frozen_manifest.json')['plans']==rows
    raw=[r for r in rows if r['method'] not in PRE]
    first=['full',FIELDS[3],FIELDS[4],FIELDS[5],FIELDS[8]]
    assert len(raw)==242
    for i,part in enumerate(([r for r in raw if r['removed'] in first],[r for r in raw if r['removed'] not in first])):
        label='direct'+str(i+1)
        if (OUT/f'receipts_{label}.csv').exists():continue
        codes=[d['code'] for d in part]
        print(label,len(codes),flush=True)
        for _ in range(200):
            if all((CACHE/(tag(d,h)+'.json')).is_file() for d in part for h in HEADS):break
            time.sleep(5)
        else:raise RuntimeError('Complete train.py before continuing')
        if not (OUT/f'plans_{label}.csv').exists(): plans(part,label,8 if not i else 20)
        tasks=[(st,'S0',c) for st in n.STAGES for c in codes]
        replay(codes,tasks,13 if not i else 25,label)
if __name__=='__main__':dispatch()
