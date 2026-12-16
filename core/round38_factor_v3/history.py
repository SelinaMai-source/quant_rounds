"""Recover only legal prior records, including pre-event warmup."""
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from core.round28.data import sources,_range
from core.round27.io import write_json,write_parquet
from core.stock_readonly import sha256_file
from core.round37_core_pool.experiment import HEADS
from core.round30_r7_v1.baseline import KEYS
from coalpha.state import freeze
PROJECT=Path(__file__).resolve().parents[4]
ROOT=PROJECT/'result/round38_factor_v3'
OLD=ROOT.parent/'round35_r7_v1'

def recover():
    old,new,prepared=sources(PROJECT)
    start=date(2014,1,1)
    fields=['open','high','low','close','pre_close','volume','amount','limit_up','limit_down']
    raw=_range(old,new,'daily_raw',KEYS+fields+['paused'],start=start)
    print('raw',raw.shape,raw.trade_date.min(),raw.trade_date.max(),flush=True)
    price=raw.loc[(~raw.paused.fillna(True)) & (raw.volume>0) & (raw.pre_close>0) & (raw.close>0),
                  KEYS+fields].sort_values(KEYS[::-1],ignore_index=True)
    del raw
    value=_range(old,new,'daily_valuation',KEYS+['turnover_rate','available_at'],start=start)
    available=pd.to_datetime(value.available_at).dt.normalize()<=value.trade_date
    rejected=int((~available).sum())
    value=value.loc[available & value.turnover_rate.ge(0),KEYS+['turnover_rate']]
    price=price.merge(value,on=KEYS,how='left',validate='one_to_one',sort=False)
    del value
    key=pd.concat([pd.read_parquet(OLD/f'data/{h.name}_{name}.parquet',columns=KEYS)
                  for name in ('train','candidates') for h in HEADS]).drop_duplicates()
    key=key.loc[key.trade_date.between('2015-01-01','2026-11-30')].sort_values(KEYS,ignore_index=True)
    index=pd.MultiIndex.from_frame(price[KEYS]).get_indexer(pd.MultiIndex.from_frame(key))
    print('keys',len(key),'unmatched',sum(index<0),flush=True)
    rows=index[:,None]-np.arange(61)
    valid=(rows>=0)&(price.instrument_id.to_numpy()[rows]==key.instrument_id.to_numpy()[:,None])
    assert np.all(price.trade_date.to_numpy()[rows][valid] <= np.broadcast_to(key.trade_date.to_numpy()[:,None],rows.shape)[valid])
    history={x:np.where(valid,price[x].to_numpy(dtype=float,na_value=np.nan)[rows],np.nan)
             for x in fields+['turnover_rate']}
    hist=ROOT/'private/history.npz'
    keys=ROOT/'private/keys.parquet'
    np.savez(hist,**history)
    write_parquet(keys,key)
    archive=ROOT.parent/'round27/prepared/manifest.json'
    audit=dict(source=['ZyQuant DataSnapshot through 2026-07-24','Hermes canonical Round27 from 2026-07-25'],
       fields=fields+['turnover_rate'],tables=['daily_raw','daily_valuation'],valid_bars=len(price),
       asof=str(price.trade_date.max().date()),start=str(start),unmatched=int(sum(index<0)),
       rejected_unavailable=rejected,candidate_keys=len(key),history_sha=sha256_file(hist),
       key_sha=sha256_file(keys),archive_sha=sha256_file(archive),snapshot_sha=sha256_file(old.path/'manifest.json'))
    freeze(ROOT/'sources.json',audit)
    print(audit,flush=True)

if __name__=='__main__':
    recover()
