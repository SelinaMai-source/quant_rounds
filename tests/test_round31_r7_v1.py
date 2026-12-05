"""Round31 formula, causal-cutoff and R7 scope checks."""
import numpy as np
import pandas as pd
import pytest

from core.round30.minutes import GRID
from core.round31_r7_v1.accounts import no_risk,score05
from core.round31_r7_v1.contract import BASELINE_STRATEGY_ID,E0,FORMAL,MATRIX
from core.round31_r7_v1.financial import events,quarter_profit,surprise
from core.round31_r7_v1.market_factors import fip_window,lag_difference
from core.round31_r7_v1.analysis import holm


def test_exact_r7_matrix_and_neutral_score05():
    assert BASELINE_STRATEGY_ID=="R7_FS01122_DUAL90_10_CLEAN"
    assert E0=="R31_E0_R7V1" and len(FORMAL)==6 and len(MATRIX)==11
    day=pd.Timestamp("2025-01-02")
    alpha=pd.DataFrame({"signal_date":[day]*6,"instrument_id":list("ABCDEF"),"score":[.99,.9,.8,.7,.6,.5]})
    values=alpha[["signal_date","instrument_id"]].rename(columns={"signal_date":"trade_date"})
    for v in ([0.]*6,[np.nan]*6,[0.,1.,3.,4.,np.nan,np.nan]):
        pd.testing.assert_frame_equal(score05(alpha,values.assign(factor=v),"factor"),alpha,check_exact=True)
    out=score05(alpha,values.assign(factor=[0,1,2,3,4,5]),"factor")
    assert out.iloc[0].score-alpha.iloc[0].score==pytest.approx(.05*(.5/6-.5))
    assert len(out)==len(alpha)


def test_risk_removed_reinstates_date_from_pre_risk_rows():
    days=pd.date_range("2026-01-01",periods=3)
    raw=pd.DataFrame({"signal_date":days,"instrument_id":list("ABC"),"score":1.})
    prior=no_risk(raw)
    assert prior["signal_date"].tolist()==list(days)
    assert prior["allocation_multiplier"].eq(1).all()


def test_sue_conversion_and_temporal_revision_isolation():
    cumulative={}
    net={q:float(q*q+.2*q+(q%4)**2) for q in range(20)}
    ods=[]
    actual={}
    cross={}
    for q in range(20):
        day=pd.Timestamp("2015-01-15")+pd.Timedelta(days=95*q)
        value=sum(net[t] for t in range(q-q%4,q+1))
        cumulative[q]=value
        ods.append((day,q,q,value,q))
        actual[q]=day
        cross[day,q]=net[q]
    frame=pd.DataFrame(ods,columns=["published","release","period","profit","source_id"])
    assert quarter_profit(cumulative,0)==net[0]
    assert quarter_profit(cumulative,2)==pytest.approx(net[2])
    first,_=events(frame,actual,cross)
    target=14
    expected=(net[target]-net[target-4]-np.mean([net[k]-net[k-4] for k in range(target-8,target)]))/np.std(
              [net[k]-net[k-4] for k in range(target-8,target)],ddof=1)
    assert surprise(cumulative,target)[0]==pytest.approx(expected)
    assert first[target][1]==pytest.approx(expected)
    late=frame.iloc[-1].copy()
    late["period"]=10
    late["profit"]=1e12
    altered,_=events(pd.concat([frame,late.to_frame().T]),actual,cross)
    assert altered[target]==first[target]


def test_fip_61_prices_60_returns_strictly_before_d_and_same_mask():
    c=np.r_[np.cumprod(np.linspace(.98,1.04,80)),99,100]
    valid=np.ones(len(c),bool)
    links=np.ones(len(c),bool)
    at=61
    f,r,n,state=fip_window(c,valid,links,at)
    before=np.diff(np.log(c[:61]))
    assert n==60 and state=="OK" and r==pytest.approx(np.log(c[60]/c[0]))
    assert f==pytest.approx(abs(r)*((before>0).sum()-(before<0).sum())/60)
    changed=c.copy()
    changed[at:]*=99
    assert fip_window(changed,valid,links,at)==(f,r,n,state)
    bad=valid.copy();bad[0]=False
    assert np.isnan(fip_window(c,bad,links,at)[0]) and np.isnan(fip_window(c,bad,links,at)[1])


def test_minute_pairs_do_not_cross_lunch_or_first_touch():
    rng=np.random.default_rng(4)
    c=10+rng.normal(size=len(GRID))*.02
    v=rng.integers(1,5000,len(c)).astype(float)
    high=c+.02
    high[160]=11
    result=lag_difference(GRID,high,c,v,11)
    assert result[1]==156 and result[2]==GRID[160] and result[3]=="OK"
    live_later=c.copy();live_later[160:]*=2
    assert lag_difference(GRID,high,live_later,v,11)==result
    no_first=np.arange(len(GRID))!=5
    assert lag_difference(GRID[no_first],high[no_first],c[no_first],v[no_first],11)[3]=="UNVERIFIED_FIRST_TOUCH"


def test_blocked_slot_holm_retains_full_family():
    assert np.allclose(holm([.01,.03,1,1,1,1]),[.06,.15,1,1,1,1])
