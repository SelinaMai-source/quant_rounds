"""Official-report EAR2 on the locked R7 opportunity keys."""
from datetime import date

import numpy as np
import pandas as pd

from core.round27.io import write_json,write_parquet
from core.round28.data import _range,calendar,sources
from core.round31_r7_v1.financial import REPORT_PERIOD,qid
from core.round31_r7_v1.inputs import keys
from core.stock_readonly import sha256_file

from .contract import FEATURES

KEYS = ["trade_date","instrument_id"]


def event_value(d,a,b,verified,continuous,stock,market):
    if not verified:
        return np.nan,"REPORT_DATE_OR_ID_UNVERIFIED"
    if d<=b:
        return np.nan,"PENDING"
    if d-b>20:
        return (0.,"NO_RECENT_EVENT") if continuous else (np.nan,"COVERAGE_UNKNOWN")
    sr,mr = stock[[a,b]],market[[a,b]]
    if not np.isfinite(sr).all():
        return np.nan,"WINDOW_STOCK_PAUSE_OR_PRICE"
    if not np.isfinite(mr).all():
        return np.nan,"WINDOW_MARKET_COVERAGE"
    return float(np.prod(1+sr)-np.prod(1+mr)),"EAR_ACTIVE"


def report_events(financial):
    official = financial["disclosures"]
    income = financial["income_versions"]
    for f,cols in ((official,("ACT_DATE","END_DATE")),(income,("PUBLISH_DATE","END_DATE","END_DATE_REP"))):
        for k in cols:
            f[k] = pd.to_datetime(f[k],errors="coerce")
    official = official.loc[official.END_DATE.dt.is_quarter_end&official.ACT_DATE.gt(official.END_DATE)]
    official = official.assign(period=qid(official.END_DATE))
    income = income.loc[income.END_DATE.eq(income.END_DATE_REP)&income.END_DATE.dt.is_quarter_end&
                        income.REPORT_TYPE.map(REPORT_PERIOD).eq(income.FISCAL_PERIOD)]
    income = income.assign(period=qid(income.END_DATE),
        release_time=pd.to_datetime(income.ACT_PUBTIME,format="mixed",errors="coerce").dt.normalize())
    # Calendar date must agree between recorded report publication and regulatory
    # actual disclosure. A late-evening timestamp can be on the preceding date.
    income = income.loc[income.release_time.le(income.PUBLISH_DATE)&
                        income.release_time.ge(income.PUBLISH_DATE-pd.Timedelta(days=1))&
                        income.PUBLISH_DATE.gt(income.END_DATE)]
    income = income.assign(instrument_id=income.TICKER_SYMBOL+"."+income.EXCHANGE_CD)
    dates = official.groupby(["TICKER_SYMBOL","period"],as_index=False).agg(published=("ACT_DATE","min"),
                       alternative_dates=("ACT_DATE","nunique"),notice_rows=("ID","size"),
                       official_id=("ID","min"))
    known = income.groupby(["instrument_id","PARTY_ID","period","PUBLISH_DATE"],as_index=False).agg(primary_id=("ID","min"),
                       same_date_rows=("ID","size"))
    known["TICKER_SYMBOL"] = known.instrument_id.str.split(".").str[0]
    both = dates.merge(known,left_on=["TICKER_SYMBOL","period","published"],
                       right_on=["TICKER_SYMBOL","period","PUBLISH_DATE"],how="left")
    both = both.drop(columns="PUBLISH_DATE")
    return dates,both


def canonical_equity(project,panel):
    old,new,_ = sources(project)
    days = calendar(old,new)
    wanted = set(panel.instrument_id)
    price = ["open","close","pre_close","volume","paused","limit_up"]
    raw = _range(old,new,"daily_raw",KEYS+price,start=date(2014,5,1))
    raw = raw.loc[raw.instrument_id.isin(wanted)]
    adj = _range(old,new,"daily_post_adjusted",KEYS+["adjustment_factor","close_post"],start=date(2014,5,1))
    raw = raw.merge(adj.loc[adj.instrument_id.isin(wanted)],on=KEYS,how="left",validate="one_to_one")
    instruments = pd.concat([s.table("instruments",cutoff=s.metadata.as_of_date,
              fields=["instrument_id","list_date","delist_date"]) for s in (old,new)])
    for d in ("list_date","delist_date"):
        instruments[d] = pd.to_datetime(instruments[d],errors="coerce")
    lifetime = instruments.groupby("instrument_id")[["list_date","delist_date"]].min()
    return days,raw,lifetime


def own_returns(price,days,lifetime):
    p = price.set_index("trade_date").reindex(days)
    o,c,pre,vol,pause,up,adj,post = (p[k].to_numpy(dtype=float,na_value=np.nan) for k in
                                ("open","close","pre_close","volume","paused","limit_up","adjustment_factor","close_post"))
    listed,delisted = lifetime
    alive = days>=listed
    if pd.notna(delisted):
        alive &= days<delisted
    traded=(c>0)&(pre>0)&(vol>0)&(pause==0)&alive
    prev,pa = np.r_[np.nan,c[:-1]],np.r_[np.nan,adj[:-1]]
    with np.errstate(divide="ignore",invalid="ignore"):
        ok=(adj>0)&(pa>0)&(prev>0)&np.isclose(c*adj,post,rtol=1e-8,atol=1e-6)
        ok &= np.isclose(prev/pre,adj/pa,rtol=.003,atol=0)
        stock = np.where(traded&ok,c*adj/(prev*pa)-1,np.nan)
    return stock,traded&(up>0)&(c>=up-.0001)


def period_due(days):
    schedule = []
    for yr in range(2012,2027):
        schedule.extend([(pd.Timestamp(yr,4,30),yr*4),(pd.Timestamp(yr,8,31),yr*4+1),
                         (pd.Timestamp(yr,10,31),yr*4+2)])
    dates,periods = zip(*schedule,strict=True)
    index = pd.DatetimeIndex(dates).searchsorted(days,side="left")-1
    return np.asarray(periods)[np.maximum(index,0)]


def materialize(project,root,financial):
    panel = keys(root)
    days,raw,lifetime = canonical_equity(project,panel)
    market = pd.read_parquet(project/"result/round32_r7_v1/data/market_delay_inputs.parquet").set_index("trade_date").reindex(days)
    dates,both = report_events(financial)
    pub = dict(tuple(dates.groupby("TICKER_SYMBOL")))
    check = dict(tuple(both.dropna(subset=["instrument_id"]).groupby("instrument_id")))
    listing = financial["issuer_listing"]
    listing = listing.loc[listing.ASSET_CLASS.eq("E")].assign(instrument_id=lambda z:z.TICKER_SYMBOL+"."+z.EXCHANGE_CD)
    party = listing.dropna(subset=["PARTY_ID"]).groupby("instrument_id").PARTY_ID.agg(lambda v:tuple(v.unique())).to_dict()
    all_y = []
    reasons = []
    no_events = pd.DataFrame(columns=dates.columns)
    prices = dict(tuple(raw.groupby("instrument_id")))
    due = period_due(days)
    for sec,g in panel.groupby("instrument_id",sort=False):
        stock,hit = own_returns(prices[sec],days,lifetime.loc[sec]) if sec in prices and sec in lifetime.index else (
                                  np.full(len(days),np.nan),np.zeros(len(days),dtype=bool))
        matched = check.get(sec)
        allowed = party.get(sec,())
        if matched is not None:
            matched = matched.loc[matched.PARTY_ID.isin(allowed)]
            count = matched.groupby("period").PARTY_ID.nunique()
            match = matched.loc[matched.period.map(count).eq(1)].set_index("period")
        else:
            match = pd.DataFrame()
        ticker = sec.split(".")[0]
        timeline = pub.get(ticker,no_events).sort_values(["published","period"]).reset_index(drop=True)
        times = timeline.published.to_numpy(dtype="datetime64[ns]")
        count = market["count"].to_numpy()-np.isfinite(stock)
        rets = np.divide(market["sum"].to_numpy()-np.where(np.isfinite(stock),stock,0),count,
                         out=np.full(len(days),np.nan),where=count>=20)
        for i in days.get_indexer(g.trade_date):
            if i<0:
                raise AssertionError("Signal outside official exchange calendar")
            j = times.searchsorted(days[i].to_datetime64(),side="left")-1
            ret20 = np.prod(1+stock[i-20:i])-1 if i>=20 and np.isfinite(stock[i-20:i]).all() else np.nan
            fields = [pd.NaT,pd.NaT,pd.NaT,pd.NaT,np.nan,None,None]
            f = np.nan
            state = "COVERAGE_UNKNOWN"
            if j>=0:
                r = timeline.iloc[j]
                q = int(r.period)
                a = days.searchsorted(r.published,side="right")
                b = a+1
                ok = q in match.index and r.alternative_dates==1
                covered = q>=due[i] and all(x in match.index and match.loc[x,"published"]<days[i] for x in range(q-3,q+1)) if ok else False
                f,state = event_value(i,a,b,ok,covered,stock,rets)
                if a<len(days):
                    fields = [r.published,days[a],days[b] if b<len(days) else pd.NaT,
                              pd.Timestamp(year=q//4,month=3*((q%4)+1),day=1)+pd.offsets.MonthEnd(0),
                              i-b,int(r.official_id),int(match.loc[q,"primary_id"]) if ok else None]
            recent = int(hit[max(0,i-20):i].sum())
            all_y.append((days[i],sec,f,state,ret20,recent,bool(hit[i]),*fields))
    columns = KEYS+[FEATURES["Q1"],"status","ret20","prior20_close_limits","signal_is_close_limit",
               "report_date","available_a","window_b","report_period","age_after_b","official_id","income_date_id"]
    out = pd.DataFrame(all_y,columns=columns).sort_values(KEYS)
    path = root/"factors/Q1.parquet"
    write_parquet(path,out)
    event = out.loc[out.status.eq("EAR_ACTIVE")]
    counts = out.assign(year=out.trade_date.dt.year).groupby(["year","status"],as_index=False).size()
    counts.to_csv(root/"factors/ear_coverage_by_year.csv",index=False)
    event_cols = KEYS+[FEATURES["Q1"],"report_date","available_a","window_b","report_period","age_after_b","official_id","income_date_id"]
    checked = pd.concat([event.nlargest(20,FEATURES["Q1"]),event.nsmallest(20,FEATURES["Q1"]),
                         event.sample(min(24,len(event)),random_state=17)]).drop_duplicates(KEYS)
    checked[event_cols].to_csv(root/"diagnostics/ear_event_samples.csv",index=False)
    write_json(root/"audit/factor_Q1.json",{"status":"COMPLETE","sha256":sha256_file(path),"rows":len(out),
        "finite":int(out[FEATURES["Q1"]].notna().sum()),"active_stock_days":len(event),
        "verified_distinct_stock_report_events":int(event[["instrument_id","official_id"]].drop_duplicates().shape[0]),
        "status_counts":out.status.value_counts().to_dict(),"report_rows":len(dates),
        "candidates_prior20_limit_present":int(out.prior20_close_limits.gt(0).sum()),
        "candidates_signal_observed_close_limit":int(out.signal_is_close_limit.sum()),
        "market_hash":sha256_file(project/"result/round32_r7_v1/data/market_delay_inputs.parquet"),
        "report_policy":"Regulatory ACT_DATE equals same-issuer regular primary income publication date, with same/prior-evening recorded release time. Technical vendor time and profit values not used. Ambiguous same-period multi-date NO SIGNAL. Continuous verified most recent 4 periods and reporting deadline for verified non-event zero.",
        "daily_price_filter":"Phase-independent warmup, no forward observations. Own stock trading and exact prior exchange-day adjacent post-close chain"})
    print("EAR",len(event),len(out),out.status.value_counts().to_dict(),flush=True)
