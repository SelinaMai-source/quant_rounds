"""Target the corrected identity, time clock, attribution and risk."""
import numpy as np
import pandas as pd
import pytest

from core.local_executor import round7_fixed_sleeve_config
from core.round30_r7_v1.analysis import match_lots
from core.round30_r7_v1.baseline import fuse
from core.round30_r7_v1.contract import BASELINE_STRATEGY_ID, COSTS, E0, ECONOMIC, HEADS, MATRIX, NOISES, STAGES
from core.round30_r7_v1.inputs import open_quotes
from core.round7.risk import compute_daily_allocations


def test_complete_r7_identity():
    assert BASELINE_STRATEGY_ID == "R7_FS01122_DUAL90_10_CLEAN"
    assert E0 == "R30R_E0_R7V1"
    assert len(ECONOMIC)==30 and len(NOISES)==3 and len(MATRIX)*len(COSTS)*len(STAGES)==272
    assert tuple(f for f in HEADS["five"].features if f!="g0_amount_log")==HEADS["ten"].features
    assert len(HEADS["five"].features)==14
    c=round7_fixed_sleeve_config()
    assert c.top_k==2 and c.rank_name_budget_nav_fractions==(.30,.10)
    assert c.exit_mode=="close_from_d2" and c.market_up_ratio_min is c.open_gap_min is c.open_gap_max is None


def test_filter_precedes_fusion_and_missing_head_keys_raise():
    d=pd.Timestamp("2026-01-06")
    a=pd.DataFrame({"signal_date":[d]*3,"instrument_id":list("ABC"),"score":[1.,.4,.7]})
    b=a.assign(score=[1.,.8,.1])
    g=a[["signal_date","instrument_id"]].assign(d1_open_gap=[-.03,-.01,.07])
    q=fuse(a,b,g)
    assert q.instrument_id.tolist()==["B","C"]
    assert q["score"].tolist()==pytest.approx([.95,.55])
    with pytest.raises(RuntimeError,match="universes"):
        fuse(a,b.iloc[:2],g)


def test_frozen_risk_thresholds_are_applied_even_with_no_development_rows():
    days=pd.bdate_range("2026-01-05",periods=25)
    state=pd.DataFrame({"signal_date":days[-4:],"style_score":[.1,.9,.3,.2],"auction_score":[.9,.3,.9,.5]})
    raw=pd.DataFrame({"trade_date":days,"market_up_ratio":[.7]*23+[.2,.2],
                      "market_limit_count":[90]*21+[70,70,70,70]})
    out,proof=compute_daily_allocations(state,raw,frozen_thresholds=(.32333333333333336,.5993333333333334))
    assert out["allocation_multiplier"].tolist()==[.375,.5,.25,0.]
    assert proof["style_low_threshold"]==.32333333333333336
    assert proof["auction_high_threshold"]==.5993333333333334


def test_open_clock_ignores_full_day_volume_and_uses_correct_reference():
    days=pd.bdate_range("2026-01-05",periods=3)
    q=pd.DataFrame({"trade_date":days,"instrument_id":"A","open":[10.,11.,12.],"pre_close":[9.,10.5,11.5],
                    "limit_up":[12.,12.,12.],"paused":False,"volume":[1,0,10]})
    k=q[["trade_date","instrument_id"]]
    a=open_quotes(k,q,days)
    b=open_quotes(k,q.assign(volume=12e8),days)
    pd.testing.assert_frame_equal(a,b)
    assert a["known_gap"].iloc[0]==pytest.approx(11/10.5-1)
    assert a["open_reason"].tolist()==["ok","buy_open_limit_up","D1_OUTSIDE_AVAILABLE_WINDOW"]
    assert np.isnan(a["known_gap"].iloc[-1])


def test_top2_rank_change_is_common_lot_with_exact_net_path():
    q=pd.DataFrame({"signal_date":[pd.Timestamp("2024-01-02")],"instrument_id":["A"],"quantity":[300],
                    "raw_profit_per_share":[1.],"net_pnl":[297.],"explicit_fees":[2.],"slippage_cny":[1.],
                    "state":["CLOSED"],"selection_rank":[1],"net_return":[.10],"actual_exit_date":[pd.Timestamp("2024-01-04")]}).set_index(["signal_date","instrument_id"])
    b=q.assign(quantity=100,net_pnl=98.,explicit_fees=1.,selection_rank=2)
    a, _=match_lots(q,b,-199.)
    assert (a["common_fills"],a["new_fills"],a["deleted_fills"],a["common_rank_changes"])==(1,0,0,1)
    assert a["quantity_effect_cny"]==-200 and a["reconciliation_error_cny"]==0
