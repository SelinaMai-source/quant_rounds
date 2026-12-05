"""Causal kernels for sparse factors. Feed admission is separate from computation."""
import numpy as np
import pandas as pd


def choose_bond(amount,eligible,end):
    """amount is indexed by exchange session, columns assigned sorted bond codes."""
    if end<20:
        return None
    window = amount[end-20:end]
    exists = np.isfinite(window)&(window>0)
    sizes = exists.sum(axis=0)
    average = np.divide(np.where(exists,window,0).sum(axis=0),sizes,
                        out=np.full(len(sizes),-np.inf),where=eligible&(sizes>=15))
    return int(np.argmax(average)) if np.isfinite(average).any() else None


def issuer_market(bond_return,issuer_codes,issuer):
    """Across all exchange-eligible, current-day bond returns using observed trades."""
    cross = bond_return[:,issuer_codes!=issuer]
    enough = np.isfinite(cross).sum(axis=1)>=20
    med = np.full(len(cross),np.nan)
    med[enough] = np.nanmedian(cross[enough],axis=1)
    return med


def bond_residual(bond,stock,issuer_ex_market,end):
    if end<60:
        return np.nan,0,"HISTORY_SHORT"
    sl = slice(end-60,end)
    y = bond[sl]
    X = np.column_stack((stock[sl],issuer_ex_market[sl]))
    visible = np.isfinite(y)&np.isfinite(X).all(axis=1)
    n = int(visible.sum())
    if n<40:
        return np.nan,n,"HISTORY_SHORT"
    y,X = y[visible],X[visible]
    test = [stock[end],issuer_ex_market[end]]
    if not np.isfinite([bond[end],*test]).all():
        return np.nan,n,"MISSING_CURRENT_MARKET"
    mu,scale = X.mean(axis=0),X.std(axis=0)
    if np.min(scale)<=1e-12:
        return np.nan,n,"DEGENERATE"
    design = np.column_stack((np.ones(n),(X-mu)/scale))
    b,_,rank,sv = np.linalg.lstsq(design,y,rcond=None)
    if rank!=3 or sv[0]/sv[-1]>1e8:
        return np.nan,n,"DEGENERATE"
    residual = y-design@b
    sigma = np.sqrt((residual@residual)/(n-rank))
    if sigma<=1e-10:
        return np.nan,n,"DEGENERATE"
    return float(np.clip((bond[end]-np.r_[1,(test-mu)/scale]@b)/sigma,-3,3)),n,"OK"


def unlock_known(events,days,end,volume,covered):
    """Process verified version rows with one share-basis aggregate or distinct holders.

    'available_at' is local Shanghai and obtained from contemporaneous source evidence.
    'basis_multiplier' is a point-in-time changes-in-shares multiplier. A deliberately
    missing multiplier is an uncertainty instead of a quiet use of price adjustments.
    """
    if not covered or end<20 or end+5>=len(days):
        return np.nan,np.nan,"UNKNOWN_COVERAGE"
    deadline = days[end+1]+pd.Timedelta(hours=9,minutes=15)
    relevant = events.loc[events.available_at.le(deadline)]
    version = relevant.groupby("event_key")["available_at"].transform("max")
    now = relevant.loc[relevant.available_at.eq(version)&~relevant.cancelled]
    now = now.loc[now.float_date.between(days[end+1],days[end+5])]
    if not now[["shares","basis_multiplier"]].notna().all(axis=None):
        return np.nan,np.nan,"UNKNOWN_SHARE_BASIS"
    shares = 0.
    for _,e in now.groupby("event_key"):
        if e.duplicated(["line_id"]).any():
            e = e.drop_duplicates()
            if e.duplicated(["line_id"]).any():
                return np.nan,np.nan,"CONFLICTING_VERSION"
        aggregate = e.loc[e.is_aggregate]
        detail = e.loc[~e.is_aggregate]
        if len(aggregate)>1:
            return np.nan,np.nan,"DUPLICATE_TOTAL"
        a = float((aggregate.shares*aggregate.basis_multiplier).sum())
        q = float((detail.shares*detail.basis_multiplier).sum())
        if len(aggregate) and len(detail) and not np.isclose(a,q,rtol=0,atol=.01):
            return np.nan,np.nan,"DETAIL_TOTAL_CONFLICT"
        shares += a if len(aggregate) else q
    raw = volume[end-20:end]
    raw = raw[np.isfinite(raw)&(raw>0)]
    if len(raw)<15:
        return np.nan,shares,"ADV_HISTORY_SHORT"
    return float(np.log1p(shares/raw.mean())),shares,"OK" if shares else "KNOWN_ZERO"


def median_book(returns):
    order = np.argsort(returns,axis=1,kind="stable")
    return (np.take_along_axis(returns,order,axis=1),
            np.argsort(order,axis=1,kind="stable"),np.isfinite(returns))


def issuer_median(book,own):
    values,position,finite = book
    n = finite.sum(axis=1)-finite[:,own].sum(axis=1)
    excluded = np.sort(np.where(finite[:,own],position[:,own],values.shape[1]),axis=1)
    first = np.maximum(0,(n-1)//2)
    second = np.maximum(0,n//2)
    for remove in excluded.T:
        first += remove<=first
        second += remove<=second
    ix = np.flatnonzero(n>=20)
    result = np.full(len(n),np.nan)
    result[ix] = (values[ix,first[ix]]+values[ix,second[ix]])*.5
    return result
