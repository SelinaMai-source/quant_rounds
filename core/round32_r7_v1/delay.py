"""Daily price delay from a fixed exchange calendar and leave-own-out market."""
from datetime import date

import numpy as np
import pandas as pd

from core.round27.io import write_json,write_parquet
from core.round28.data import _range,calendar,sources,table
from core.round31_r7_v1.inputs import keys
from core.stock_readonly import sha256_file

from .contract import FIELDS,digest

KEYS = ["trade_date","instrument_id"]


def lag_market(market):
    lags = np.full((len(market),5),np.nan)
    for lag in range(5):
        lags[lag:,lag] = market[:len(market)-lag]
    return lags


def delay_window(stock,market,end):
    if end<124:
        return [np.nan,np.nan,np.nan,np.nan,0,*([np.nan]*5),"HISTORY_SHORT"]
    y = stock[end-120:end]
    X = market[end-120:end]
    valid = np.isfinite(y)&np.isfinite(X).all(axis=1)
    n = int(valid.sum())
    empty = [np.nan,np.nan,np.nan,np.nan,n,*([np.nan]*5)]
    if n<100:
        return [*empty,"INSUFFICIENT_VALID"]
    y,X = y[valid],X[valid]
    yc = y-y.mean()
    sst = yc@yc
    scale = X.std(axis=0)
    if sst<=1e-20 or np.any(scale<=1e-12):
        return [*empty,"DEGENERATE"]
    z = (X-X.mean(axis=0))/scale
    b,_,rank,sv = np.linalg.lstsq(z,yc,rcond=None)
    if rank!=5 or sv[0]/sv[-1]>1e8:
        return [*empty,"DEGENERATE"]
    residual = yc-z@b
    u = 1-(residual@residual)/sst
    zr = z[:,0]
    br = (zr@yc)/(zr@zr)
    restricted_error = yc-zr*br
    r = 1-(restricted_error@restricted_error)/sst
    rest = [r,u,u-r,n,*(b/scale)]
    if u<.05:
        return [np.nan,*rest,"WEAK_FIT"]
    v = 1-r/u
    if not -1e-10<=v<=1+1e-10:
        return [np.nan,*rest,"INVALID_R2"]
    return [np.clip(v,0,1),*rest,"OK"]


def own_out(total,count,own):
    present = np.isfinite(own)
    n = count-present
    return np.divide(total-np.where(present,own,0),n,
                     out=np.full(len(n),np.nan),where=n>=20)


def materialize(project,root):
    old,new,_ = sources(project)
    days = calendar(old,new)
    start = date(2014,5,1)
    cols = ["close","pre_close","volume","paused","limit_up"]
    raw = _range(old,new,"daily_raw",KEYS+cols,start=start)
    post = _range(old,new,"daily_post_adjusted",KEYS+["adjustment_factor","close_post"],start=start)
    raw = raw.merge(post,on=KEYS,how="left",validate="one_to_one").sort_values(KEYS[::-1])
    del post
    history = pd.concat([table(x,"instruments",fields=["instrument_id","list_date","delist_date"]) for x in (old,new)])
    for column in ("list_date","delist_date"):
        history[column] = pd.to_datetime(history[column],errors="coerce")
    dates = history.groupby("instrument_id")[["list_date","delist_date"]].min()
    panel = keys(root)
    need = {sec:days.get_indexer(df.trade_date) for sec,df in panel.groupby("instrument_id",sort=False)}
    sums = np.zeros(len(days))
    counts = np.zeros(len(days),dtype=np.int32)
    lookup = {}
    date_positions = days.get_indexer(raw.trade_date)
    if (date_positions<0).any():
        raise ValueError("Market source has dates outside the trading calendar")
    raw["index"] = date_positions
    for sec,g in raw.groupby("instrument_id",sort=False):
        ticker,exchange = sec.split(".")
        market_eligible = (exchange=="XSHG" and ticker.startswith(("60","68")) or
                           exchange=="XSHE" and ticker.startswith(("00","30")) or exchange=="XBEI")
        if sec not in dates.index or not market_eligible:
            continue
        ix = g["index"].to_numpy()
        close,pre,volume,paused,up,adj,post = (g[c].to_numpy(dtype=float,na_value=np.nan) for c in [*cols,"adjustment_factor","close_post"])
        prev = np.r_[np.nan,close[:-1]]
        prev_adj = np.r_[np.nan,adj[:-1]]
        adjacent = np.r_[False,np.diff(ix)==1]
        listed,delisted = dates.loc[sec]
        if pd.isna(listed):
            continue
        alive = ix>=days.searchsorted(pd.Timestamp(listed))
        if pd.notna(delisted):
            alive &= ix<days.searchsorted(pd.Timestamp(delisted))
        traded = (close>0)&(pre>0)&(volume>0)&(paused==0)&alive
        with np.errstate(divide="ignore",invalid="ignore"):
            verified = (adj>0)&(prev_adj>0)&(prev>0)&adjacent&np.isclose(close*adj,post,rtol=1e-8,atol=1e-6)
            verified &= np.isclose(prev/pre,adj/prev_adj,rtol=.003,atol=0)
            stock = np.where(traded&verified,close*adj/(prev*prev_adj)-1,np.nan)
        good = np.isfinite(stock)
        sums[ix[good]] += stock[good]
        counts[ix[good]] += 1
        if sec in need:
            r = np.full(len(days),np.nan)
            r[ix] = stock
            amt = r.copy()
            amt[ix] = np.where(traded,volume,np.nan)
            hits = np.zeros(len(days))
            hits[ix] = traded&(up>0)&(close>=up-.0001)
            lookup[sec] = (r,amt,hits)
    del raw
    rows = []
    for sec,ix in need.items():
        if sec not in lookup:
            continue
        r,q,hits = lookup[sec]
        X = lag_market(own_out(sums,counts,r))
        for i in ix:
            if i<0:
                raise AssertionError("Unrecognized candidate calendar date")
            av = q[max(0,i-20):i]
            vol = np.nan if np.isfinite(av).sum()<15 else np.log(np.nanmean(av))
            rows.append([days[i],sec,*delay_window(r,X,i),vol,float(hits[max(0,i-120):i].sum())])
    fields = [FIELDS["P3"],"restricted_r2","unrestricted_r2","delta_r2","valid_obs",
              *[f"market_beta_lag{i}" for i in range(5)],"status","log_adv20","prior_limit_count120"]
    out = panel.merge(pd.DataFrame(rows,columns=KEYS+fields),on=KEYS,how="left",validate="one_to_one")
    out["status"] = out.status.fillna("NO_LINKED_EQUITY")
    out["delay_available"] = out[FIELDS["P3"]].notna().astype("int8")
    path = root/"factors/P3.parquet"
    write_parquet(path,out)
    market = pd.DataFrame({"trade_date":days,"sum":sums,"count":counts})
    mpath = root/"data/market_delay_inputs.parquet"
    write_parquet(mpath,market)
    prior_file = project/"result/round28/audit/source_files.csv"
    archived = pd.read_csv(prior_file)
    manifest = archived[archived.path.str.contains(r"/daily_raw/|/daily_post_adjusted/|/trade_calendar/|/instruments/")]
    verified = [p for p in manifest.itertuples(index=False) if pd.notna(p.sha256)]
    from pathlib import Path
    for p in verified:
        if sha256_file(Path(p.path))!=p.sha256:
            raise RuntimeError(f"Inherited archived price source changed: {p.file}")
    manifest.to_csv(root/"audit/price_input_partitions.csv",index=False)
    audit = {"status":"COMPLETE","sha256":sha256_file(path),"market_input_sha256":sha256_file(mpath),
             "source_fingerprints":[old.metadata.fingerprint,new.metadata.fingerprint],
             "raw_archive_manifest_sha256":sha256_file(root/"audit/price_input_partitions.csv"),
             "raw_partitions_verified":len(verified),"market_min":str(market.loc[market['count'].ge(20),'trade_date'].min().date()),
             "market_max":str(days[-1].date()),"stock_days":len(out),"finite":int(out.delay_available.sum()),
             "missing_causes":out.status.value_counts().to_dict(),"source_assumptions":"D-1 final quotes available by D+1 09:15; no historical publication timestamps for archive.",
             "candidate_shares":"raw volume actual shares, <=D-1; same-session prices CNY; adjusted simple returns"}
    write_json(root/"audit/factor_P3.json",audit)
    print("Price delay",audit,flush=True)
