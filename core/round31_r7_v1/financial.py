"""Disclosure-vintage SUE using consolidated report records and independent PIT checks."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
from itertools import groupby
from math import isfinite

import numpy as np
import pandas as pd

from core.round27.hermes import _module
from core.round27.io import write_json,write_parquet
from core.round28.data import calendar,sources
from core.stock_readonly import sha256_file

from .contract import FEATURES
from .inputs import keys

REPORT_PERIOD={"Q1":3,"S1":6,"Q3":9,"A":12}
QUERIES={
"income_versions":"SELECT ID,PARTY_ID,TICKER_SYMBOL,EXCHANGE_CD,ACT_PUBTIME,PUBLISH_DATE,END_DATE_REP,END_DATE,REPORT_TYPE,FISCAL_PERIOD,MERGED_FLAG,CURRENCY_CD,N_INCOME_ATTR_P,UPDATE_TIME,_version,_is_deleted FROM hermes.vw_fdmt_is_new WHERE MERGED_FLAG='1' AND CURRENCY_CD='CNY' AND REPORT_TYPE IN ('Q1','S1','Q3','A') AND END_DATE>='2011-01-01' AND PUBLISH_DATE<='2026-11-30'",
"pit_single_quarter":"SELECT ID,PARTY_ID,PUBLISH_DATE,END_DATE_REP,END_DATE,FISCAL_PERIOD,MERGED_FLAG,IS_CALC,N_INCOME_ATTR_P,UPDATE_TIME,_version,_is_deleted FROM hermes.fdmt_is_n_q_pit WHERE MERGED_FLAG='1' AND END_DATE>='2011-01-01' AND PUBLISH_DATE<='2026-11-30'",
"disclosures":"SELECT ID,TICKER_SYMBOL,END_DATE,ACT_DATE,INTL_PUBLISH_DATE,UPDATE_TIME,_version,_is_deleted FROM hermes.equity_report_predisclo WHERE END_DATE>='2011-01-01' AND ACT_DATE<='2026-11-30'",
"issuer_listing":"SELECT SECURITY_ID,PARTY_ID,TICKER_SYMBOL,EXCHANGE_CD,LIST_DATE,DELIST_DATE,ASSET_CLASS,_version,_is_deleted FROM hermes.md_security WHERE EXCHANGE_CD IN ('XSHG','XSHE','XBEI') AND LIST_DATE<='2026-11-30'"
}


def download(root):
    folder=root/"cache"
    work={name:query for name,query in QUERIES.items() if not (folder/f"{name}.tsv").is_file()}
    if not work:
        return
    config=Path.home()/".config/hermes.env"
    setting={}
    if config.exists():
        for raw in config.read_text().splitlines():
            item,sep,value=raw.strip().removeprefix("export ").partition("=")
            if sep:
                setting[item]=value.strip().strip("\"'")
    import os
    auth=[os.getenv(key,setting.get(key)) for key in ("HERMES_CLICKHOUSE_URL","HERMES_CLICKHOUSE_USER","HERMES_CLICKHOUSE_PASSWORD")]
    if not all(auth):
        raise RuntimeError("Authorized Hermes HTTP settings are unavailable")
    fetch=_module("extract_first_board_microstructure_clickhouse")._query
    with ThreadPoolExecutor(4) as workers:
        futures=[workers.submit(fetch,*auth,q,folder/f"{name}.tsv") for name,q in work.items()]
        for task in futures:
            task.result()


def quarter_profit(values,q):
    if q not in values or not np.isfinite(values[q]):
        return np.nan
    return float(values[q]) if q%4==0 else float(values[q]-values.get(q-1,np.nan))


def surprise(values,q):
    periods={t:quarter_profit(values,t) for t in range(q-12,q+1)}
    seasonal=np.array([periods[t]-periods[t-4] for t in range(q-8,q+1)])
    if not np.isfinite(seasonal).all():
        return np.nan,"INSUFFICIENT_12Q_HISTORY"
    delta=seasonal[:-1]
    sigma=delta.std(ddof=1)
    if sigma==0:
        return np.nan,"ZERO_HISTORY_STD"
    return float((seasonal[-1]-delta.mean())/sigma),"EVENT_OK"


def events(rows,actual,cross):
    """Reveal all values in an official report together, then freeze its first SUE."""
    known={}
    seen={}
    missed={}
    ordered=rows.sort_values(["published","release"],kind="stable").itertuples(index=False,name=None)
    for (day,release),iter_doc in groupby(ordered,key=lambda row:row[:2]):
        if release not in actual or day<actual[release]:
            continue
        doc=list(iter_doc)
        primary=next((row[4] for row in doc if row[2]==release),None)
        if primary is None:
            continue
        buckets={}
        for _,_,period,profit,_ in doc:
            if isfinite(profit):
                buckets.setdefault(period,set()).add(profit)
            else:
                buckets.setdefault(period,set())
        proposed={p:next(iter(v)) if len(v)==1 else np.nan for p,v in buckets.items()}
        equity=known|proposed
        current=quarter_profit(equity,release)
        reference=cross.get((day,release),np.nan)
        valid=isfinite(current) and isfinite(reference) and abs(current-reference)<=.05+1e-9*abs(reference)
        # Comparative revisions become available only on this publication date.
        if valid:
            known=equity
        if day==actual[release] and release not in seen:
            v,state=surprise(known,release) if valid else (np.nan,"PIT_QUARTER_UNVERIFIED")
            seen[release]=(day,v,state,primary if len(buckets[release])==1 else None,valid)
        elif day>actual[release] and release not in seen:
            missed[release]=day
    return seen,missed


def qid(s):
    return s.dt.year*4+s.dt.quarter-1


def materialize(project,root):
    try:
        download(root)
    except (OSError,RuntimeError) as error:
        write_json(root/"audit/factor_P1.json",{"status":"BLOCKED_DATA","reason":str(error)})
        write_json(root/"audit/pit_checks.json",{"status":"BLOCKED_DATA"})
        return
    raw={}
    specs={}
    for n,query in QUERIES.items():
        p=root/"cache"/f"{n}.tsv"
        x=pd.read_csv(p,sep="\t",na_values=[r"\N"],dtype={"TICKER_SYMBOL":str},low_memory=False)
        identity=x.columns[0]
        latest=x.sort_values("_version",kind="stable").drop_duplicates(identity,keep="last")
        raw[n]=latest.loc[latest["_is_deleted"].eq(0)].copy()
        specs[n]={"file":str(p.relative_to(root)),"sha256":sha256_file(p),"rows":len(x),"retained_rows":len(raw[n]),
                  "bytes":p.stat().st_size,"source_query":query,"local_delivery_utc":datetime.fromtimestamp(p.stat().st_mtime,timezone.utc).isoformat()}
    a,ref,official,listing=(raw[f] for f in QUERIES)
    for frame,cols in ((a,("PUBLISH_DATE","END_DATE","END_DATE_REP")),(ref,("PUBLISH_DATE","END_DATE","END_DATE_REP")),
                       (official,("ACT_DATE","END_DATE")),(listing,("LIST_DATE","DELIST_DATE"))):
        for c in cols:
            frame[c]=pd.to_datetime(frame[c],errors="coerce")
    a=a.loc[a.REPORT_TYPE.map(REPORT_PERIOD).eq(a.FISCAL_PERIOD)&a.END_DATE.dt.is_quarter_end&a.END_DATE_REP.dt.is_quarter_end]
    pub=pd.to_datetime(a.ACT_PUBTIME,errors="coerce",format="mixed").dt.normalize()
    a=a.loc[pub.notna()&pub.le(a.PUBLISH_DATE)&a.PUBLISH_DATE.gt(a.END_DATE_REP)]
    a=a.assign(period=qid(a.END_DATE),release=qid(a.END_DATE_REP)).rename(
      columns={"PUBLISH_DATE":"published","N_INCOME_ATTR_P":"profit","ID":"source_id"})
    ref=ref.loc[ref.FISCAL_PERIOD.eq(3)&ref.END_DATE_REP.eq(ref.END_DATE)]
    ref=ref.assign(release=qid(ref.END_DATE)).dropna(subset=["PARTY_ID","N_INCOME_ATTR_P","PUBLISH_DATE"])
    agg=ref.groupby(["PARTY_ID","PUBLISH_DATE","release"]).N_INCOME_ATTR_P.agg(["first","nunique"])
    cross={p:g.droplevel(0)["first"].to_dict() for p,g in agg.loc[agg["nunique"].eq(1)].groupby(level=0)}
    official=official.loc[official.END_DATE.dt.is_quarter_end&official.ACT_DATE.gt(official.END_DATE)]
    official=official.assign(release=qid(official.END_DATE))
    oc=official.groupby(["TICKER_SYMBOL","release"]).ACT_DATE.min().reset_index()
    actual={t:dict(zip(g.release,g.ACT_DATE,strict=True)) for t,g in oc.groupby("TICKER_SYMBOL")}
    listing=listing.loc[listing.ASSET_CLASS.eq("E")].dropna(subset=["PARTY_ID","LIST_DATE","TICKER_SYMBOL","EXCHANGE_CD"])
    listing=listing.assign(instrument_id=listing.TICKER_SYMBOL+"."+listing.EXCHANGE_CD)
    listing={s:g[["PARTY_ID","LIST_DATE","DELIST_DATE"]] for s,g in listing.groupby("instrument_id")}
    task=keys(root)
    old,new,_=sources(project)
    days=calendar(old,new)
    id_rows={p:g[["published","release","period","profit","source_id"]] for p,g in a.groupby("PARTY_ID",sort=False)}
    out=[]
    per_period=[]
    for name,g in task.groupby("instrument_id",sort=False):
        tick=name.split(".")[0]
        ann=actual.get(tick,{})
        listing_ids=listing.get(name)
        security=g.copy()
        security["party_id"]=np.nan
        if listing_ids is not None:
            for rec in listing_ids.itertuples(index=False):
                active=security.trade_date.ge(rec.LIST_DATE)&(security.trade_date.le(rec.DELIST_DATE) if pd.notna(rec.DELIST_DATE) else True)
                same=security.party_id.isna()|security.party_id.eq(rec.PARTY_ID)
                security.loc[active&same,"party_id"]=rec.PARTY_ID
                security.loc[active&~same,"party_id"]=-1
        reports={p:events(id_rows[p],ann,cross.get(p,{}))[0] for p in security.party_id.dropna().unique() if p in id_rows}
        for p,book in reports.items():
            per_period.extend({"report_year":int(q//4),"status":x[2],"count":1} for q,x in book.items())
        timeline=sorted((d,q) for q,d in ann.items())
        known_periods=set()
        ptr=0
        for r in security.itertuples(index=False):
            D=r.trade_date
            j=days.get_loc(D)
            while ptr<len(timeline) and timeline[ptr][0]<D:
                known_periods.add(timeline[ptr][1]);ptr+=1
            q=max(known_periods,default=None)
            record=reports.get(r.party_id,{}).get(q)
            ranked=False
            v,age,state,published,rid=np.nan,np.nan,"ANNOUNCEMENT_COVERAGE_UNKNOWN",pd.NaT,None
            if q is not None:
                date0=ann[q]
                available=int(days.searchsorted(date0,side="right"))
                age=j-available
                if record is None:
                    state="MISSING_OR_UNVERIFIED_FORMAL_REPORT"
                else:
                    published,base,why,rid,verified=record
                    # Match the independent disclosed-period inventory through D, and
                    # require continuous observed disclosure history before interpreting zero.
                    linked=all(k in known_periods and k in reports[r.party_id] and reports[r.party_id][k][-1] for k in range(q-3,q+1))
                    if age<20:
                        v=base*(1-age/20)
                        state=why
                        ranked=bool(np.isfinite(v) and v!=0)
                    elif verified and linked:
                        v=0.
                        state="CONFIRMED_NO_RECENT_REPORT"
                    elif not verified:
                        state="PIT_QUARTER_UNVERIFIED"
            out.append((D,name,v,age,state,bool(ranked),published,rid))
    result=pd.DataFrame(out,columns=["trade_date","instrument_id",FEATURES["P1"],"report_age","status","nonzero_event","official_publish_date","source_record_id"])
    write_parquet(root/"factors/P1.parquet",result)
    pd.DataFrame(per_period).groupby(["report_year","status"],as_index=False)["count"].sum().to_csv(root/"audit/sue_pit_by_year.csv",index=False)
    write_proof(root, specs)


def write_proof(root, specs=None):
    path=root/"factors/P1.parquet"
    result=pd.read_parquet(path)
    timeline=pd.read_csv(root/"audit/sue_pit_by_year.csv").groupby("status")["count"].sum()
    events=int(timeline.sum())
    checked=int(events-timeline.get("PIT_QUARTER_UNVERIFIED",0))
    active=int(result.nonzero_event.sum())
    if specs is None:
        specs={}
        for name,query in QUERIES.items():
            file=root/"cache"/f"{name}.tsv"
            identity=pd.read_csv(file,sep="\t",nrows=0).columns[0]
            id_rows=pd.read_csv(file,sep="\t",usecols=[identity,"_version","_is_deleted"])
            visible=id_rows.sort_values("_version",kind="stable").drop_duplicates(identity,keep="last")
            specs[name]={"file":str(file.relative_to(root)),"sha256":sha256_file(file),"rows":len(id_rows),
                         "retained_rows":int(visible["_is_deleted"].eq(0).sum()),"bytes":file.stat().st_size,
                         "source_query":query,"local_delivery_utc":datetime.fromtimestamp(file.stat().st_mtime,timezone.utc).isoformat()}
    report={"status":"COMPLETE" if checked and active else "BLOCKED_PIT","sha256":sha256_file(path),
            "rows":len(result),"finite":int(result[FEATURES["P1"]].notna().sum()),"nonzero_event":active,
            "source_files":specs,"first_report_events_assessed":events,"independent_single_quarter_confirmations":checked,
            "resolved_frozen_surprises":int(timeline.get("EVENT_OK",0)),
            "missing_public_event_candidate_rows":int(result.status.eq("MISSING_OR_UNVERIFIED_FORMAL_REPORT").sum()),
            "status_rows":{k:int(v) for k,v in result.status.value_counts().items()},
            "clock":"official ACT_DATE matched to original income PUBLISH_DATE, public stamp no later; next exchange session, strict",
            "versions":"CNY consolidated first-report cumulative records with same-release PIT single-quarter agreement; subsequent official comparatives only after that publication; block conflicts and uncorroborated current quarter",
            "zeros":"four consecutive official dates jointly verified through signal; current report >=20 exchange sessions old; source gaps remain unknown",
            "unit":"CNY before standardized dimensionless output"}
    write_json(root/"audit/factor_P1.json",report)
    write_json(root/"audit/pit_checks.json",report)
