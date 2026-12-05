"""Build the original-issuer bond residual from actual SDK daily quotes."""
from datetime import date

import numpy as np
import pandas as pd

from core.round27.io import write_json,write_parquet
from core.round28.data import _range,calendar,sources
from core.round31_r7_v1.inputs import keys
from core.stock_readonly import sha256_file

from .contract import FIELDS,STATES
from .sources import bond_listing
from .sparse import bond_residual,choose_bond,median_book,issuer_median

KEYS = ["trade_date","instrument_id"]


def ymd(series):
    return pd.to_datetime(series.astype(str).str.replace(r"\.0$","",regex=True),
                          format="%Y%m%d",errors="coerce")


def bond_prices(quotes,days,code,issue):
    prices = quotes.set_index("trade_date").reindex(days)
    close,hi,lo,volume,amount = (prices[k].to_numpy(float) for k in ("close","high","low","volume","amount"))
    with np.errstate(divide="ignore",invalid="ignore"):
        vwap = amount/volume/(10 if code.endswith(".SH") else 1)
        quoted = close/np.r_[np.nan,close[:-1]]-1
    traded = (volume>0)&(amount>0)&(hi>=lo)&(lo>0)&(close>=lo-.002)&(close<=hi+.002)
    traded &= (vwap>=lo-.02)&(vwap<=hi+.02)
    real = traded&np.r_[False,traded[:-1]]
    windows = np.zeros(len(days),dtype=bool)
    if pd.notna(issue):
        for yr in range(issue.year+1,days[-1].year+1):
            anniversary = issue + pd.DateOffset(years=yr-issue.year)
            if anniversary>days[-1]+pd.Timedelta(days=7):
                break
            p = days.searchsorted(anniversary)
            windows[max(0,p-5):min(len(days),p+6)] = True
    returns = np.where(real&~windows&(np.abs(quoted)<=.35)&pd.notna(issue),quoted,np.nan)
    return returns,np.where(traded,amount,np.nan),int((real&windows).sum()),int((real&(np.abs(quoted)>.35)).sum()),int(((volume>0)&~traded).sum())


def equity_returns(project,names):
    old,new,_ = sources(project)
    days = calendar(old,new)
    cols = KEYS+["close","pre_close","open","volume","paused"]
    raw = _range(old,new,"daily_raw",cols,start=date(2014,1,1))
    raw = raw[raw.instrument_id.isin(names)]
    adj = _range(old,new,"daily_post_adjusted",KEYS+["adjustment_factor","close_post"],start=date(2014,1,1))
    raw = raw.merge(adj[adj.instrument_id.isin(names)],on=KEYS,how="left",validate="one_to_one")
    series = {}
    for sec,g in raw.groupby("instrument_id"):
        g = g.set_index("trade_date").reindex(days)
        c,pre,o,v,p,adj,post = (g[k].to_numpy(float,na_value=np.nan) for k in ["close","pre_close","open","volume","paused","adjustment_factor","close_post"])
        a = np.r_[np.nan,adj[:-1]]
        old = np.r_[np.nan,c[:-1]]
        with np.errstate(divide="ignore",invalid="ignore"):
            consistent=(old>0)&(pre>0)&(a>0)&(adj>0)&np.isclose(old/pre,adj/a,rtol=.003,atol=0)
            consistent &= np.isclose(c*adj,post,rtol=1e-8,atol=1e-6)
            r=np.where(consistent&(c>0)&(v>0)&(p==0),c*adj/(old*a)-1,np.nan)
            gap=np.r_[np.where((c[:-1]>0)&(o[1:]>0)&(p[1:]==0),o[1:]/c[:-1]-1,np.nan),np.nan]
        series[sec]=(r,gap)
    return days,series


def materialize(project,root):
    from core.round30_r7_v1.baseline import read
    proof = read(root/"audit/bond_download.json")
    for row in proof:
        file = root/row["file"]
        if row["sha256"] and (not file.is_file() or sha256_file(file)!=row["sha256"]):
            raise RuntimeError("Bond file changed")
    all_x = bond_listing(root)
    stock = pd.read_csv(project/"result/round31_r7_v1/cache/issuer_listing.tsv",sep="\t",
                        dtype={"TICKER_SYMBOL":str},na_values=r"\N")
    stock = stock.loc[stock.ASSET_CLASS.eq("E")&stock._is_deleted.eq(0)].copy()
    stock["stock_code"] = stock.TICKER_SYMBOL+"."+stock.EXCHANGE_CD.map({"XSHG":"SH","XSHE":"SZ","XBEI":"BJ"})
    party = stock.dropna(subset=["PARTY_ID"]).groupby("stock_code").PARTY_ID.agg(lambda s:tuple(s.unique()))
    def blocks(prefix):
        pth = sorted((root/"cache/bonds").glob(f"{prefix}_*.parquet"))
        return pd.concat([pd.read_parquet(p) for p in pth],ignore_index=True)
    issue = blocks("issuance")
    iq = ["MARKET_CODE","STOCK_CODE","LISTED_DATE","LIST_ONL_DATE","LIST_RATION_DATE","IS_SEPARATION","INTEREST_FRE_QUENCY","COUPON_TXT"]
    issue = issue[iq].drop_duplicates()
    issue = issue.loc[~issue.duplicated("MARKET_CODE",keep=False)].set_index("MARKET_CODE")
    issue["listed_day"],issue["issue_day"],issue["ration_day"] = (ymd(issue[k]) for k in ("LISTED_DATE","LIST_ONL_DATE","LIST_RATION_DATE"))
    sl = issue["STOCK_CODE"].map(party).map(lambda x: x if isinstance(x,tuple) else ())
    listing = all_x.groupby("code").agg({"LIST_DATE":"nunique","PARTY_ID":"nunique"})
    eligible = all_x.loc[all_x.code.map(listing.LIST_DATE).eq(1)&all_x.code.map(listing.PARTY_ID).eq(1)]
    eligible = eligible.sort_values("_version").drop_duplicates("code",keep="last").set_index("code").sort_index()
    eligible = eligible.join(issue)
    eligible["listed"] = pd.to_datetime(eligible.LIST_DATE,errors="coerce")
    eligible["delisted"] = pd.to_datetime(eligible.DELIST_DATE,errors="coerce")
    eligible["verified_map"] = [sec in sl.index and pd.notna(v.PARTY_ID) and v.PARTY_ID in sl.loc[sec] and
                                v.listed==v.listed_day and v.IS_SEPARATION==0
                                for sec,v in eligible.iterrows()]
    eligible["coupon_check"] = eligible.verified_map & eligible.INTEREST_FRE_QUENCY.eq("Y1") & eligible.issue_day.eq(
          eligible.ration_day) & eligible.COUPON_TXT.notna() & eligible.issue_day.le(eligible.listed)
    quotes = blocks("quotes")
    quotes["trade_date"] = pd.to_datetime(quotes.kline_time,errors="coerce").dt.normalize()
    quotes = quotes[["code","trade_date","close","high","low","volume","amount"]].drop_duplicates()
    conflicting = quotes.duplicated(["code","trade_date"],keep=False)
    quotes = quotes.loc[~conflicting]
    quotes_by = dict(tuple(quotes.groupby("code")))
    panel = keys(root)
    stocks = eligible.loc[eligible.verified_map,"STOCK_CODE"].dropna().unique()
    suffixes = {".SH":".XSHG",".SZ":".XSHE",".BJ":".XBEI"}
    xstocks = [sec[:-3]+suffixes[sec[-3:]] for sec in stocks if sec[-3:] in suffixes]
    days,eq = equity_returns(project,set(xstocks)&set(panel.instrument_id))
    dates = days.to_numpy()
    r = np.full((len(days),len(eligible)),np.nan)
    amount = r.copy()
    diagnostics = {"coupon_neighborhood_removed":0,"unexplained_extreme_removed":0,"unit_or_ohlc_inconsistent":0}
    codes = list(eligible.index)
    cidx = {c:i for i,c in enumerate(codes)}
    for c,v in eligible.iterrows():
        ix = cidx[c]
        if c not in quotes_by or not v.verified_map:
            continue
        close,qty,n_coupon,n_extreme,n_unit = bond_prices(quotes_by[c],days,c,v.issue_day if v.coupon_check else pd.NaT)
        alive = days>=v.listed
        if pd.notna(v.delisted):
            alive &= days<v.delisted
        r[:,ix] = np.where(alive,close,np.nan)
        amount[:,ix] = np.where(alive,qty,np.nan)
        for k,n in zip(diagnostics,(n_coupon,n_extreme,n_unit),strict=True):
            diagnostics[k] += n
    known_stock_party = party.loc[party.map(len).eq(1)].map(lambda values: values[0])
    # Market controls are formed from genuine individual CB observations, including
    # issuers absent from R7. The own issuer is removed in every regression row.
    issuer = eligible.PARTY_ID.to_numpy()
    mapped = eligible.STOCK_CODE.to_numpy()
    rows = []
    controls = {}
    market_book = median_book(r)
    for sec,g in panel.groupby("instrument_id"):
        short = sec.split(".")[0]+"."+{"XSHG":"SH","XSHE":"SZ","XBEI":"BJ"}[sec.split(".")[1]]
        stock_issuer = known_stock_party.get(short,np.nan)
        candidates = np.flatnonzero((mapped==short)&eligible.verified_map.to_numpy())
        uncertain = np.flatnonzero((issuer==stock_issuer)&~eligible.verified_map.to_numpy())
        known = eligible.iloc[candidates]
        maybe = eligible.iloc[uncertain]
        equity,gap = eq.get(sec,(np.full(len(days),np.nan),np.full(len(days),np.nan)))
        for i in days.get_indexer(g.trade_date):
            active,available,enough = 0,0,0
            factor,n,ticker = np.nan,0,None
            state = "NO_ELIGIBLE_BOND"
            if i<1 or pd.isna(stock_issuer):
                state = "UNKNOWN_ISSUER_MAPPING"
                active = np.nan
            else:
                prev = days[i-1]
                possibly_active = len(maybe) and (maybe.listed.le(prev)&(maybe.delisted.isna()|maybe.delisted.gt(prev))).any()
                listed = (known.listed.le(prev)&(known.delisted.isna()|known.delisted.gt(prev))).to_numpy()
                if listed.any():
                    state = "PAST_BOND_AMOUNT_INSUFFICIENT_OR_MISSING"
                    active = 1
                    pick = choose_bond(amount[:,candidates],listed,i)
                    if pick is not None:
                        j = candidates[pick]
                        ticker = codes[j]
                        if stock_issuer not in controls:
                            controls[stock_issuer] = issuer_median(market_book,issuer==stock_issuer)
                        m = controls[stock_issuer]
                        factor,n,state = bond_residual(r[:,j],equity,m,i)
                        available = int(np.isfinite([r[i,j],equity[i],m[i]]).all())
                        enough = int(n>=40)
                elif possibly_active:
                    active = np.nan
                    state = "UNKNOWN_ISSUER_MAPPING"
            rows.append((dates[i],sec,factor,active,available,enough,int(np.isfinite(factor)),n,ticker,state,gap[i],stock_issuer))
    out = pd.DataFrame(rows,columns=KEYS+[FIELDS["P1"],*STATES["P1"],"valid_obs","selected_bond","status","close_to_open","issuer_id"])
    path = root/"factors/P1.parquet"
    write_parquet(path,out)
    included = out.loc[out[FIELDS["P1"]].notna()]
    suspension = blocks("suspend")
    status = "COMPLETE" if len(included) else "BLOCKED_PIT"
    write_json(root/"audit/factor_P1.json",{"status":status,"sha256":sha256_file(path),"stock_days":len(out),
        "finite":len(included),"issuers":int(included.issuer_id.nunique()),"selected_bonds":int(included.selected_bond.nunique()),
        "download_batches":len(proof),"missing_download_batches":sum(not x["sha256"] for x in proof),
        "raw_bond_quote_rows":len(quotes),"suspend_event_rows":len(suspension),
        "listing_codes":len(eligible),"verified_issuer_mapping":int(eligible.verified_map.sum()),
        "issuer_mapped_with_annual_coupon_terms":int(eligible.coupon_check.sum()),
        "delisted_mapped":int((eligible.delisted.le(days[-1])&eligible.verified_map).sum()),
        "selected_bond_market_timing":"D-1 trailing selection, residual realized D at close",
        "conflicting_quote_rows":int(conflicting.sum()),"missing_causes":out.status.value_counts().to_dict(),
        **diagnostics})
    print("CB finite",len(included),"issuers",included.issuer_id.nunique(),flush=True)
