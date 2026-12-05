"""As-of formula for a validated unlock feed. Admission is a separate source gate."""
import numpy as np
import pandas as pd


def date_only_available(dates,sessions):
    """At the opening of the first exchange session strictly after the date."""
    i=sessions.searchsorted(pd.DatetimeIndex(dates).normalize(),side="right")
    known=pd.Series(pd.NaT,index=range(len(i)),dtype="datetime64[ns]")
    valid=i<len(sessions)
    known.loc[valid]=sessions[i[valid]]
    return known


def scheduled_ratio(events,sessions,i,float_shares,complete_coverage):
    """Accept only verified per-batch versions and legally mapped eligible sessions."""
    if not complete_coverage or not np.isfinite(float_shares) or float_shares<=0 or i+5>=len(sessions):
        return np.nan,"UNKNOWN_COVERAGE_OR_FLOAT"
    published=events.loc[events.available_at.le(sessions[i]+pd.Timedelta(hours=15))].drop_duplicates()
    latest=published.groupby("event_id").available_at.transform("max")
    due=published.loc[published.available_at.eq(latest)]
    if due.duplicated(["event_id","line_id"]).any():
        return np.nan,"INCONSISTENT_DUPLICATE"
    if due.groupby("event_id").cancelled.nunique().gt(1).any():
        return np.nan,"CONFLICTING_STATUS"
    due=due.loc[~due.cancelled]
    if due.eligible_session.isna().any() or due.groupby("event_id").eligible_session.nunique().gt(1).any():
        return np.nan,"UNKNOWN_EFFECTIVE_DATE"
    due=due.loc[due.eligible_session.between(sessions[i+1],sessions[i+5])]
    quantity=0.
    for _,r in due.groupby("event_id"):
        if r.eligible_session.nunique()!=1 or not np.isfinite(r.shares).all() or r.shares.lt(0).any():
            return np.nan,"UNKNOWN_DATE_OR_QUANTITY"
        header=r.loc[r.is_total,"shares"]
        lines=r.loc[~r.is_total,"shares"]
        if len(header)>1 or (len(header) and len(lines) and abs(header.iloc[0]-lines.sum())>.01):
            return np.nan,"TOTAL_DETAIL_CONFLICT"
        quantity+=header.iloc[0] if len(header) else lines.sum()
    return -float(quantity)/float_shares,"OK" if quantity else "CONFIRMED_ZERO"
