"""Materialize the requested factors while retaining blocked experiment slots."""
import hashlib

from core.round27.io import write_json,write_parquet
from core.round30_r7_v1.baseline import KEYS,read
from core.stock_readonly import sha256_file

from .contract import FEATURES
from .inputs import keys
from .market_factors import daily,minutes


def noise(day,code):
    token=f"R31_NOISE_V1|{day.date()}|{code}"
    return int(hashlib.sha256(token.encode()).hexdigest()[:13],16)/16**13


def materialize(project,root,trial,workers,resume):
    def cached(key):
        p=root/"audit"/f"factor_{key}.json"
        f=root/"factors"/f"{key}.parquet"
        if resume and p.exists():
            r=read(p)
            return (r["status"].startswith("BLOCKED") or (f.exists() and r["sha256"]==sha256_file(f)))
        return False
    if any(x in trial for x in ("P2","RET60")) and not all(cached(x) for x in ("P2","RET60")):
        daily(project,root)
    if "P3" in trial and not cached("P3"):
        minutes(project,root,workers)
    if "P1" in trial and not cached("P1"):
        from .financial import materialize as earnings
        earnings(project,root)
    if "NOISE" in trial and not cached("NOISE"):
        a=keys(root)
        a[FEATURES["NOISE"]]=[noise(d,i) for d,i in a[KEYS].itertuples(index=False,name=None)]
        p=root/"factors/NOISE.parquet"
        write_parquet(p,a)
        write_json(root/"audit/factor_NOISE.json",{"status":"COMPLETE","sha256":sha256_file(p),"rows":len(a),"finite":len(a)})
    return {x:read(root/"audit"/f"factor_{x}.json")["status"] for x in trial}
