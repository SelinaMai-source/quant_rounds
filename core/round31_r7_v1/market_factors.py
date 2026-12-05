"""Price-path factors on the locked calendar and the actual pre-limit minute clock."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import pandas as pd

from core.round27.io import write_json,write_parquet
from core.round28.data import _range,calendar,sources
from core.round30.minutes import GRID,archive_path,repair_minutes
from core.stock_readonly import sha256_file

from .contract import FEATURES
from .inputs import keys

KEYS=["trade_date","instrument_id"]
PRICE=["close","pre_close","volume","paused","limit_up"]
TICK_HALF=.00500001
SYMBOLS=["MISSING_STOCK_DAY","UNVERIFIED_MINUTE_QUOTES","UNVERIFIED_FIRST_TOUCH"]


def fip_window(close,valid,adjacent,i):
    """Sixty exact exchange-day returns from sixty-one potential closes."""
    if i<61 or not valid[[i-61,i-1]].all():
        return np.nan,np.nan,0,"MISSING_ENDPOINT"
    C=close[i-61:i]
    good=valid[i-61:i]
    paired=good[1:]&good[:-1]&adjacent[i-60:i]
    usable=int(paired.sum())
    if usable<50:
        return np.nan,np.nan,usable,"FEWER_THAN_50_VALID_RETURNS"
    r=np.log(C[1:][paired]/C[:-1][paired])
    ret=float(np.log(C[-1]/C[0]))
    return abs(ret)*((r>0).sum()-(r<0).sum())/usable,ret,usable,"OK"


def daily(project,root):
    universe=keys(root)
    old,new,_=sources(project)
    days=calendar(old,new)
    raw=_range(old,new,"daily_raw",KEYS+PRICE,start=date(2014,8,1))
    post=_range(old,new,"daily_post_adjusted",KEYS+["adjustment_factor","close_post"],start=date(2014,8,1))
    ids=set(universe.instrument_id)
    daily=raw.loc[raw.instrument_id.isin(ids)].merge(post.loc[post.instrument_id.isin(ids)],on=KEYS,how="left",validate="one_to_one")
    need={s:days.get_indexer(g.trade_date) for s,g in universe.groupby("instrument_id",sort=False)}
    rows=[]
    for sec,g in daily.groupby("instrument_id",sort=False):
        df=g.set_index("trade_date").reindex(days)
        cr,pr,v,p,adj,cp=(df[f].to_numpy(dtype=float,na_value=np.nan) for f in ("close","pre_close","volume","paused","adjustment_factor","close_post"))
        with np.errstate(divide="ignore",invalid="ignore"):
            v_adj=cr*adj
            linked=np.isclose(np.r_[np.nan,cr[:-1]]/pr,adj/np.r_[np.nan,adj[:-1]],rtol=.003,atol=0)
        valid=(cr>0)&(adj>0)&(v>0)&(p==0)&np.isclose(v_adj,cp,atol=1e-6,rtol=1e-8)
        for i in need.get(sec,()):
            f,r,n,state=fip_window(v_adj,valid,linked,i)
            rows.append((days[i],sec,f,r,n,state))
    frame=universe.merge(pd.DataFrame(rows,columns=KEYS+[FEATURES["P2"],FEATURES["RET60"],"valid_returns","status"]),
                         how="left",on=KEYS,validate="one_to_one")
    np.testing.assert_array_equal(frame[FEATURES["P2"]].notna(),frame[FEATURES["RET60"]].notna())
    for fid in ("P2","RET60"):
        path=root/"factors"/f"{fid}.parquet"
        write_parquet(path,frame)
        write_json(root/"audit"/f"factor_{fid}.json",{"status":"COMPLETE","sha256":sha256_file(path),"rows":len(frame),
                   "first":str(frame.trade_date.min().date()),"last":str(frame.trade_date.max().date()),
                   "finite":int(frame[FEATURES[fid]].notna().sum()),"missing_reasons":frame.status.value_counts().to_dict(),
                   "same_mask_as_companion":True,"data_source_fingerprints":[old.metadata.fingerprint,new.metadata.fingerprint],
                   "source":"Hermes daily_raw plus daily_post_adjusted; prior date raw preclose vs multiplier step tested",
                   "unit":"natural log returns; raw volume shares; raw close CNY"})


def lag_difference(minutes,bar_high,close,volume,limit):
    if len(minutes)==0 or not np.isfinite(limit) or limit<=0:
        return np.nan,0,np.nan,"MISSING_STOCK_DAY"
    if len(np.unique(minutes))!=len(minutes) or not np.isin(minutes,GRID).all() or np.any(np.diff(minutes)<=0):
        return np.nan,0,np.nan,"UNVERIFIED_MINUTE_QUOTES"
    hits=np.flatnonzero((bar_high>=limit-TICK_HALF)&np.isfinite(bar_high))
    if not len(hits):
        return np.nan,0,np.nan,"UNVERIFIED_FIRST_TOUCH"
    at=hits[0]
    minute=int(minutes[at])
    # A gap before the first observed touch leaves the actual first touch unknown.
    prefix=GRID[GRID<=minute]
    if not np.array_equal(minutes[:at+1],prefix):
        return np.nan,0,minute,"UNVERIFIED_FIRST_TOUCH"
    m,c,v=minutes[:at],close[:at],volume[:at]
    ok=np.isfinite(c)&(c>0)&np.isfinite(v)&(v>0)
    if len(m)<3:
        return np.nan,0,minute,"EARLY_TOUCH"
    pair=(np.diff(m)[:-1]==1)&(np.diff(m)[1:]==1)&ok[:-2]&ok[1:-1]&ok[2:]
    n=int(pair.sum())
    if n<30:
        possible=((np.diff(m)[:-1]==1)&(np.diff(m)[1:]==1)).sum()
        return np.nan,n,minute,"EARLY_TOUCH" if possible<30 else "INSUFFICIENT_REAL_PAIRS"
    with np.errstate(divide="ignore",invalid="ignore"):
        r=np.diff(np.log(c))
    a=np.column_stack([v[1:-1][pair],r[1:][pair],r[:-1][pair],v[2:][pair]])
    if np.any(a.std(axis=0)==0):
        return np.nan,n,minute,"ZERO_VARIANCE"
    rho=np.corrcoef(a,rowvar=False)
    diff=float(rho[0,1]-rho[2,3])
    if abs(diff)>2+1e-12 or not np.isfinite(diff):
        raise AssertionError("Invalid pre-limit correlation")
    return diff,n,minute,"OK"


def _minute_frame(path,names,day):
    if not path.exists():
        return pd.DataFrame()
    frame=pd.read_parquet(path,columns=["instrument_id","bar_time","high","close","volume"],
                          filters=[("instrument_id","in",list(names))])
    c=pd.to_datetime(frame.bar_time,utc=True).dt.tz_convert("Asia/Shanghai")
    t=c.dt.normalize().dt.tz_localize(None).eq(day)&c.dt.second.eq(0)&c.dt.microsecond.eq(0)
    frame=frame.loc[t].assign(clock=(c.dt.hour*60+c.dt.minute).loc[t]).sort_values(["instrument_id","clock"])
    return frame


def minute_day(args):
    project,root,day,block=args
    p=archive_path(project,day)
    supplemental=[project/f"result/round30/data/minute_supplement/{day.date()}.parquet",root/f"data/minute_supplement/{day.date()}.parquet"]
    originals=_minute_frame(p,block.instrument_id,day)
    all_frames=[originals,*[_minute_frame(x,block.instrument_id,day) for x in supplemental]]
    lookup=[dict(tuple(f.groupby("instrument_id",sort=False))) if len(f) else {} for f in all_frames]
    result=[]
    for row in block.itertuples(index=False):
        choice=(np.nan,0,np.nan,"MISSING_STOCK_DAY")
        for g in lookup:
            d=g.get(row.instrument_id)
            if d is None:
                continue
            if (not np.isfinite(row.close) or float(d.high.max())>row.limit_up+TICK_HALF or
                (d.clock.iloc[-1]==899 and abs(row.close-d.close.iloc[-1])>1e-4)):
                choice=(np.nan,0,np.nan,"UNVERIFIED_MINUTE_QUOTES")
                continue
            choice=lag_difference(d.clock.to_numpy(),d.high.to_numpy(dtype=float),d.close.to_numpy(dtype=float),
                                  d.volume.to_numpy(dtype=float),row.limit_up)
            if choice[3] not in SYMBOLS:
                break
        result.append((day,row.instrument_id,*choice))
    used=[(str(p.relative_to(project)) if p.is_relative_to(project) else str(p),sha256_file(p),p.stat().st_size)
          for p in [p,*supplemental] if p.exists()]
    return result,used


def minutes(project,root,workers):
    universe=keys(root)
    old,new,_=sources(project)
    raw=_range(old,new,"daily_raw",KEYS+["close","limit_up"],start=date(2015,1,1))
    universe=universe.merge(raw,on=KEYS,how="left",validate="one_to_one")
    jobs=[(project,root,day,block) for day,block in universe.groupby("trade_date")]
    columns=KEYS+[FEATURES["P3"],"valid_pairs","first_touch_minute","status"]
    def build(tasks):
        rows,files=[],[]
        with ThreadPoolExecutor(max_workers=min(workers,10)) as p:
            for a,b in p.map(minute_day,tasks):
                rows.extend(a);files.extend(b)
        return pd.DataFrame(rows,columns=columns),files
    result,files=build(jobs)
    gaps=result.loc[result.status.isin(SYMBOLS),KEYS]
    prior=project/"result/round30/private/minute_factors.parquet"
    expected=read_prior(project)
    if sha256_file(prior)!=expected["sha256"]:
        raise AssertionError("Prior minute recovery ledger differs")
    checked=pd.read_parquet(prior,columns=KEYS+["n3_status"]).query("n3_status == 'DAILY_CLOSE_OR_OPEN_UNAVAILABLE_OR_MISMATCH'")
    need=gaps.merge(checked[KEYS],on=KEYS,how="left",indicator=True,validate="one_to_one")
    new_need=need.loc[need["_merge"].eq("left_only"),KEYS]
    recovered=repair_minutes(root,new_need)
    if recovered["download_files"]:
        dates=set(new_need.trade_date)
        extra,newfiles=build([j for j in jobs if j[2] in dates])
        result=pd.concat([result.loc[~result.trade_date.isin(dates)],extra],ignore_index=True)
        files.extend(newfiles)
    path=root/"factors/P3.parquet"
    write_parquet(path,result.sort_values(KEYS))
    pd.DataFrame(files,columns=["path","sha256","bytes"]).drop_duplicates().to_csv(root/"audit/minute_partitions.csv",index=False)
    write_json(root/"audit/factor_P3.json",{"status":"COMPLETE" if result[FEATURES["P3"]].notna().any() else "BLOCKED_DATA",
                "sha256":sha256_file(path),"rows":len(result),"finite":int(result[FEATURES["P3"]].notna().sum()),
                "missing_reasons":result.status.value_counts().to_dict(),"previously_queried_vendor_mismatches":len(gaps)-len(new_need),
                "recovery":recovered,"source":"AmazingData archived minute-start OHLCV; Round27 and previous targeted recovery; official raw legal limit CNY",
                "units":"minute volume shares as delivered, minute close CNY/share, time Asia/Shanghai", "legal_limit_half_tick":TICK_HALF})


def read_prior(project):
    import json
    return json.loads((project/"result/round30/audit/minute_factor_inputs.json").read_text())
