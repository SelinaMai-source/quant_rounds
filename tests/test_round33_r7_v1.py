"""Focused Round33 timing and selection tests."""
import numpy as np
import pandas as pd

from core.round33_r7_v1.accounts import replace_days
from core.round33_r7_v1.contract import BASELINE_STRATEGY_ID,RESTORE_DAYS
from core.round33_r7_v1.diagnostics import plan_ids
from core.round33_r7_v1.ear import event_value
from core.round33_r7_v1.unlock import date_only_available,scheduled_ratio


def test_ear_end_of_window_fresh_pending_and_nan():
    stock=np.zeros(50)
    market=np.zeros(50)
    stock[4:6]=[.05,-.02]
    market[4:6]=[.01,.02]
    v,status=event_value(6,4,5,True,True,stock,market)
    assert status=="EAR_ACTIVE" and v==(1.05*.98)-(1.01*1.02)
    stock[6:]=100
    assert event_value(6,4,5,True,True,stock,market)==(v,status)
    assert event_value(5,4,5,True,True,stock,market)[1]=="PENDING"
    assert event_value(25,4,5,True,True,stock,market)[1]=="EAR_ACTIVE"
    assert event_value(26,4,5,True,True,stock,market)==(0.,"NO_RECENT_EVENT")
    assert event_value(26,4,5,True,False,stock,market)[1]=="COVERAGE_UNKNOWN"
    stock[5]=np.nan
    assert event_value(6,4,5,True,True,stock,market)[1]=="WINDOW_STOCK_PAUSE_OR_PRICE"


def test_unlock_date_only_correction_and_no_double_counting():
    days=pd.bdate_range("2020-01-01",periods=25)
    # Friday date-only notice -> next Monday, irrespective of the time string.
    assert date_only_available([days[2]],days).iloc[0]==days[3]
    e=pd.DataFrame([["b","sum",days[3],days[5],100.,False,True],
                    ["b","stockholder",days[3],days[5],100.,False,False],
                    ["b","sum",days[4]+pd.Timedelta(hours=16),days[13],60.,False,True]],
                    columns=["event_id","line_id","available_at","eligible_session","shares","cancelled","is_total"])
    assert scheduled_ratio(e,days,4,1000,True)==(-.1,"OK")
    assert scheduled_ratio(e,days,5,1000,True)==(0.,"CONFIRMED_ZERO")
    assert scheduled_ratio(e,days,4,1000,False)[1]=="UNKNOWN_COVERAGE_OR_FLOAT"
    e.loc[e.line_id.eq("stockholder"),"shares"]=200
    assert scheduled_ratio(e,days,4,1000,True)[1]=="TOTAL_DETAIL_CONFLICT"


def test_rank_change_and_full_two_date_restoration():
    assert BASELINE_STRATEGY_ID=="R7_FS01122_DUAL90_10_CLEAN"
    when=pd.to_datetime([RESTORE_DAYS[0],RESTORE_DAYS[0],"2026-04-09","2026-04-09"])
    a=pd.DataFrame({"signal_date":when,"instrument_id":["A","B","A","B"],"score":[.5,.7,.6,.4]})
    b=a.assign(score=[.8,.4,.8,.2])
    c=replace_days(a,b,pd.to_datetime(RESTORE_DAYS[:1]))
    assert c.loc[c.signal_date.eq(when[0])].iloc[0].instrument_id=="A"
    assert c.loc[c.signal_date.eq(when[-1])].iloc[0].score==.6
    plan=pd.DataFrame({"signal_date":[when[0]],"instrument_id":["A"],"selection_rank":[2],"quantity":[100]})
    assert len(plan_ids(plan,plan.assign(quantity=200),2))==0
    assert len(plan_ids(plan,plan.assign(instrument_id="B"),2))==1
