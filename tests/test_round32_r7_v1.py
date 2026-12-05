"""Tests for causal windows and the source-version boundary."""
import numpy as np
import pandas as pd

from core.round32_r7_v1.contract import BASELINE_STRATEGY_ID,STATES,FIELDS
from core.round32_r7_v1.delay import delay_window,lag_market,own_out
from core.round32_r7_v1.sparse import bond_residual,choose_bond,issuer_median,issuer_market,median_book,unlock_known


def test_r7_and_disjoint_state_controls():
    assert BASELINE_STRATEGY_ID=="R7_FS01122_DUAL90_10_CLEAN"
    assert all(FIELDS[k] not in added for k,added in STATES.items())


def test_delay_is_lagged_and_ignores_d_and_future():
    rng = np.random.default_rng(7)
    m = rng.normal(size=250)
    x = lag_market(m)
    y = .7*x[:,2] + .2*x[:,0] + rng.normal(size=250)*.2
    answer = delay_window(y,x,180)
    assert answer[-1]=="OK" and answer[0]>.6 and answer[4]==120
    m[180:] += 10
    y[180:] *= 15
    np.testing.assert_equal(answer,delay_window(y,lag_market(m),180))
    assert np.isnan(lag_market([.01,.02])[1,2])
    y[80:103] = np.nan
    assert delay_window(y,x,180)[-1]=="INSUFFICIENT_VALID"


def test_exclude_own_at_each_market_date_and_bond_order_statistic():
    np.testing.assert_allclose(own_out(np.array([2.01,2.0]),np.array([21,20]),np.array([.01,np.nan])),[.1,.1])
    rng = np.random.default_rng(28)
    x = rng.normal(size=(120,38))
    x[rng.random(x.shape)<.25] = np.nan
    c = np.arange(x.shape[1])%11
    book = median_book(x)
    for i in range(11):
        np.testing.assert_equal(issuer_median(book,c==i),issuer_market(x,c,i))


def test_bond_selection_d1_end_exclusive_and_correct_residual():
    rng = np.random.default_rng(5)
    t = np.full((80,2),4.)
    t[60:,1] = 50
    assert choose_bond(t,np.array([True,True]),60)==0
    t[41:47,0] = np.nan
    assert choose_bond(t,np.array([True,True]),60)==1
    x,z = rng.normal(size=(2,80))*.015
    bond=.3*x+.7*z+rng.normal(size=80)*.005
    value,n,status = bond_residual(bond,x,z,60)
    assert status=="OK" and n==60 and -3<=value<=3
    bond[61:] *= 100
    assert bond_residual(bond,x,z,60)==(value,n,status)


def test_unlock_asof_revision_unit_dedup_unknown_and_zero():
    days = pd.bdate_range("2020-01-01",periods=40)
    e = 22
    deadline = days[e+1]+pd.Timedelta(hours=9,minutes=15)
    table = pd.DataFrame([
        ["event",deadline,days[e+2],60.,2.,False,True,"sum"],
        ["event",deadline,days[e+2],60.,2.,False,False,"holder"],
        ["event",deadline+pd.Timedelta(minutes=1),days[e+8],60.,2.,False,True,"sum"],
    ],columns=["event_key","available_at","float_date","shares","basis_multiplier","cancelled","is_aggregate","line_id"])
    volume = np.full(len(days),100.)
    got,q,status = unlock_known(table,days,e,volume,True)
    assert status=="OK" and got==np.log1p(1.2) and q==120
    assert unlock_known(table,days,e+1,volume,True)==(0.,0.,"KNOWN_ZERO")
    with_unknown = unlock_known(table,days,e,volume,False)
    assert with_unknown[2]=="UNKNOWN_COVERAGE" and np.isnan(with_unknown[0])
    assert unlock_known(table.assign(basis_multiplier=np.nan),days,e,volume,True)[2]=="UNKNOWN_SHARE_BASIS"
