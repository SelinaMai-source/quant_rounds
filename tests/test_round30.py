"""Round30 native execution and point-in-time tests."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from core.local_executor import baseline_fixed_sleeve_config, historical_sell_tax_bps, run_local_fixed_sleeve_backtest
from core.paths import FS00263_FEATURES
from core.round30.accounts import _plan
from core.round30.contract import COSTS, E0, ECONOMIC, EXPERIMENTS, SEEDS, TARGET, MATURITY
from core.round30.daily import leader_returns, pair_spread, pit_industry, spread_at
from core.round30.factors import noise
from core.round30.minutes import GRID, SEGMENT_ENDS, compute_day, skew
from core.round30.train import prepare


def market_example():
    days = pd.bdate_range("2026-01-05", periods=5)
    symbols = ["000001.XSHE","000002.XSHE","600001.XSHG"]
    bars = pd.DataFrame({"trade_date":np.repeat(days,3),"instrument_id":symbols*len(days),
                         "open":10., "close":10.2,"high":10.9,"low":9.8,"pre_close":10.,"limit_up":11.5,
                         "limit_down":9.,"volume":100_000,"paused":False})
    pred = pd.DataFrame({"signal_date":days[[0,0]],"instrument_id":symbols[:2],"score":[.9,.8]})
    return days,symbols,bars,pred


def test_v1_model_scope_and_execution_identity():
    assert FS00263_FEATURES == ("fb_limit_close_minute_ratio","h5_close_limit_retention","h1_last15m_volume_ratio",
                               "g0_amt_vs_5","ind_first_board_count_log","ind_stock_seal_quality_rank")
    assert SEEDS == (17,42,73,101,202) and len(ECONOMIC) == 10 and len(EXPERIMENTS)*len(COSTS)*2 == 96
    c = baseline_fixed_sleeve_config()
    assert (c.top_k,c.name_budget_nav_fraction,c.market_up_ratio_min,c.open_gap_min,c.open_gap_max,c.exit_mode) == (
        1,.30,.45,-.02,.07,"close_from_d2")
    assert (c.costs.slippage_bps,c.costs.commission_bps,c.costs.transfer_fee_bps,c.costs.sell_tax_bps) == (12.3,1,.1,5)


def test_top1_is_selected_before_raw_signal_close_gap_check():
    days,symbols,bars,pred = market_example()
    top_next = bars["instrument_id"].eq(symbols[0]) & bars["trade_date"].eq(days[1])
    bars.loc[top_next,["open","pre_close","high","limit_up"]] = [11.05,10.5,11.1,11.55]
    result = run_local_fixed_sleeve_backtest(pred,bars,config=baseline_fixed_sleeve_config(),
                                            validation_hooks={"allow_terminal_open":True})
    assert _plan(pred)["instrument_id"].tolist() == [symbols[0]]
    assert result["costs"].empty
    assert result["report"]["metrics"]["open_gap_rejections"] == 1


def test_full_market_breadth_counts_suspended_zero_and_unscored_stock():
    days,symbols,bars,pred = market_example()
    s = bars["trade_date"].eq(days[0])
    bars.loc[s & bars["instrument_id"].eq(symbols[1]), ["paused","volume","close"]] = [True,0,10.]
    bars.loc[s & bars["instrument_id"].eq(symbols[2]), "close"] = 9.9
    result = run_local_fixed_sleeve_backtest(pred.iloc[:1],bars,config=baseline_fixed_sleeve_config(),
                                            validation_hooks={"allow_terminal_open":True})
    assert result["report"]["metrics"]["market_gate_rejected_signals"] == 1
    assert result["costs"].empty


def test_mask_keeps_missing_added_feature_and_excludes_pending(tmp_path):
    data = tmp_path/"data"
    factors = tmp_path/"factors"
    private = tmp_path/"private"
    for directory in (data,factors,private):
        directory.mkdir()
    dates = pd.to_datetime(["2023-03-05","2024-03-04","2025-03-04","2025-12-31","2026-01-05"])
    frame = pd.DataFrame({"trade_date":np.repeat(dates,2),"instrument_id":["A","B"]*len(dates)})
    for key in FS00263_FEATURES:
        frame[key] = [1,2]*len(dates)
    frame[TARGET] = [.01,.03]*len(dates)
    frame[MATURITY] = frame["trade_date"] + pd.Timedelta(days=2)
    for key in ("training","candidates"):
        frame.to_parquet(data/f"{key}.parquet",index=False)
    new = next(iter(ECONOMIC.values()))
    frame[["trade_date","instrument_id"]].assign(**{new:[np.nan,5.]*len(dates)}).to_parquet(factors/"factors.parquet",index=False)
    _,_,folds = prepare(tmp_path)
    train, forecast = folds[2026]
    assert len(train) == 6 and train[new].isna().sum() == 3
    assert len(forecast) == 2 and forecast[new].isna().sum() == 1
    assert train[MATURITY].max().year == 2025


def test_chl_ends_at_previous_session_and_respects_minimum_pairs():
    close = np.repeat(10.4,26)
    high, low = np.full(26,10.8), np.full(26,9.8)
    available, linked = np.ones(26,bool), np.ones(26,bool)
    base = pair_spread(close,high,low,available,linked)
    v,n,_ = spread_at(base,20)
    assert n==19 and v>0
    high[20:] = 200
    close[20:] = 180
    assert spread_at(pair_spread(close,high,low,available,linked),20) == spread_at(base,20)
    high[19] *= 1.9
    assert spread_at(pair_spread(close,high,low,available,linked),20)[0] != v
    linked[:10] = False
    assert np.isnan(spread_at(pair_spread(close,high,low,available,linked),20)[0])


def test_leader_set_uses_lagged_cap_self_exclusion_no_refill():
    day = pd.Timestamp("2026-01-06")
    people = pd.DataFrame({"trade_date":day,"instrument_id":list("ABCDEFGHIJKL"),"industry_id":"x",
                           "market_cap":np.arange(12,0,-1),"D_oc":np.arange(12)/10,
                           "D_unlimited_valid":True,"D_market_cap":-np.arange(12)})
    target = people.loc[people["instrument_id"].isin(["A","E"]),["trade_date","instrument_id","industry_id"]]
    original = leader_returns(people,target).set_index("instrument_id")
    assert original.loc["A","r30_leader_oc_d"] == pytest.approx(.2)
    assert original.loc["E","r30_leader_oc_d"] == pytest.approx(.15)
    people.loc[people["instrument_id"].eq("D"),"D_unlimited_valid"] = False
    people["D_market_cap"] *= -100
    after = leader_returns(people,target).set_index("instrument_id")
    assert np.isnan(after.loc["A","r30_leader_oc_d"])
    assert after.loc["E","r30_leader_oc_d"] == pytest.approx(.1)


def test_industry_only_when_known_and_taxonomy_active():
    days = pd.to_datetime(["2021-12-10","2021-12-13","2021-12-14","2021-12-15"])
    timeline = pd.DataFrame({"classification":["SW_L1:SW","SW_L1:V2021","SW_L1:V2021"],
                             "first":days[[0,1,3]],"effective_to":[pd.NaT]*3,"industry_id":["old","current","future"]})
    assert list(pit_industry(timeline,days)) == ["old","current","current","future"]


def test_minute_grid_uses_only_day_d_and_missing_bar_is_nan(tmp_path, monkeypatch):
    import core.round30.minutes as minutes

    date = pd.Timestamp("2026-01-06")
    assert GRID[SEGMENT_ENDS[23]] == 11*60+29
    assert GRID[SEGMENT_ENDS[24]] == 13*60+4
    prices = np.linspace(10.,11.,240)
    expected_r = np.diff(np.log(np.r_[9.9,prices[SEGMENT_ENDS]]))
    expected = np.sqrt(48) * (expected_r**3).sum() / np.dot(expected_r,expected_r)**1.5
    assert skew(prices,9.9)[0] == pytest.approx(expected)
    valid = pd.DataFrame({"bar_time":date.tz_localize("Asia/Shanghai")+pd.to_timedelta(GRID,unit="min"),
                          "instrument_id":"A","close":prices})
    future = valid.assign(bar_time=valid["bar_time"]+pd.Timedelta(days=1),close=999)
    path = tmp_path/"prices.parquet"
    monkeypatch.setattr(minutes,"archive_path",lambda *args:path)
    q = pd.DataFrame({"instrument_id":["A"],"open":[9.9],"close":[11.]})
    pd.concat([valid,future],ignore_index=True).to_parquet(path,index=False)
    now,_ = compute_day((tmp_path,tmp_path,date,q))
    assert now[0]["r30_rskew_d"] == pytest.approx(expected)
    valid.drop(index=50).to_parquet(path,index=False)
    missing,_ = compute_day((tmp_path,tmp_path,date,q))
    assert missing[0]["n3_status"] == "INCOMPLETE_OR_DUPLICATE_MINUTE_GRID"
    assert np.isnan(missing[0]["r30_rskew_d"])


def test_fee_cutover_terminal_mark_and_one_fixed_noise():
    days,_,bars,pred = market_example()
    inputs = {"config":baseline_fixed_sleeve_config(),"start_date":days[0],"end_date":days[2]}
    pred = pred.iloc[:1].assign(signal_date=days[1])
    zero = run_local_fixed_sleeve_backtest(pred,bars,**inputs,validation_hooks={"allow_terminal_open":True})
    cost = run_local_fixed_sleeve_backtest(pred,bars,**inputs,validation_hooks={"allow_terminal_open":True,"buy_extra_slippage_bps":20})
    assert zero["trades"].empty and cost["trades"].empty
    assert zero["positions"]["trade_date"].tolist() == [days[2]]
    assert cost["nav"]["total_asset"].iloc[-1] < zero["nav"]["total_asset"].iloc[-1]
    assert cost["costs"]["entry_slippage_bps"].item() == pytest.approx(32.3)
    assert historical_sell_tax_bps("2023-08-25")==10 and historical_sell_tax_bps("2023-08-28")==5
    token = hashlib.sha256(b"R30_NOISE_V1|2026-01-05|000001.XSHE").hexdigest()
    assert noise(days[0],"000001.XSHE") == int(token[:13],16)/16**13
