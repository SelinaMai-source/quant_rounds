"""Round 28 invariants for feature timing, matching and terminal accounting."""

import numpy as np
import pandas as pd
import pytest
from first_board_hermes.baseline import RankerConfig, rolling_train_predict

from core.local_executor import round7_fixed_sleeve_config, run_local_fixed_sleeve_backtest
from core.round28.contract import digest
from core.round28 import data
from core.round28.data import circulating_shares
from core.round28.factors import compute_instrument, weights
from core.round28.train import maturity


def example():
    days = pd.bdate_range("2024-01-02", periods=255)
    values = {"open": 10., "close": 10., "low": 9., "high": 10.5, "pre_close": 10.,
              "limit_up": 11., "limit_down": 9., "volume": 100., "amount": 975.,
              "paused": False, "adjustment_factor": 1., "circulating_shares": 1_000.}
    return pd.DataFrame(values, index=days)


def factor_row(bars, day, actions=()):
    return compute_instrument(bars, [day], "000001.XSHE", bars.index[0], actions, ())[0][0]


def test_cost_mass_weights_exact_zero_and_one():
    w, residual = weights([.8, 0, 1, .3])
    np.testing.assert_allclose(w, [0, 0, .7, .3])
    assert residual == 0


def test_ratio_units_pit_and_suspension():
    bars = example()
    day = bars.index[251]
    row = factor_row(bars, day)
    assert row["t1_profit_supply"] == pytest.approx(.0025)
    assert row["overhead_cost_mass"] == 0
    after = bars.copy()
    after.loc[after.index > day, ["close", "open", "amount", "adjustment_factor"]] *= 9
    assert row == factor_row(after, day)
    paused = bars.copy()
    paused.loc[bars.index[200], ["volume", "amount"]] = 0
    paused.loc[bars.index[200], "paused"] = True
    assert factor_row(paused, day)["f3_status"] == "OK"
    paused.loc[bars.index[200], "paused"] = False
    assert factor_row(paused, day)["f3_status"] == "MISSING_OR_INVALID_WINDOW_INPUT"
    bad_units = bars.copy()
    bad_units.loc[day, "amount"] *= 10_000
    assert np.isnan(factor_row(bad_units, day)["t1_profit_supply"])


def test_split_direction_and_limit_touch_exclusion():
    bars = example()
    split = bars.index[240]
    bars.loc[split:, ["open", "close", "low", "high", "pre_close", "limit_up", "limit_down", "amount"]] *= .5
    bars.loc[split:, "adjustment_factor"] = 2
    bars["low"] *= 1.01  # ordinary sessions no longer touch the lower limit
    row = factor_row(bars, bars.index[251], [split])
    assert row["pre_event_cto20"] == pytest.approx(0)
    assert row["overhead_cost_mass"] == 0
    bars.loc[split, "high"] = bars.loc[split, "limit_up"]
    assert factor_row(bars, bars.index[251], [split])["f1_valid_sessions"] == 19


def test_capital_events_need_effective_date_and_prior_availability():
    dates = pd.bdate_range("2026-01-05", periods=5)
    events = pd.DataFrame({"effective_from": [dates[0], dates[1]],
                           "known": [dates[0] - pd.Timedelta(days=1), dates[3]],
                           "tradable_shares": [100, 200]})
    np.testing.assert_array_equal(circulating_shares(dates, events), [100, 100, 100, 100, 200])


def test_maturity_and_cache_identifiers():
    sample = pd.DataFrame({"trade_date": pd.to_datetime(["2022-12-30", "2023-01-03", "2025-12-31", "2026-01-05"]),
                           "end": pd.to_datetime(["2023-01-03", "2023-01-04", "2026-01-05", "2026-01-06"])})
    assert maturity(sample, 2026, "end").tolist() == [False, True, False, False]
    common = {"head": "five", "seed": 17, "year": 2026, "label": "label_e2_net"}
    assert len({digest({**common, "feature_order": names, "dropped": drop})
                for names, drop in [(["a", "b"], []), (["b", "a"], []), (["a"], ["b"])]}) == 3


def test_new_native_nan_preserves_fit_and_predictions_ignore_forecast_labels(tmp_path):
    dates = pd.to_datetime(["2023-01-03", "2024-01-03", "2025-01-03", "2026-01-05"])
    frame = pd.DataFrame({"trade_date": np.repeat(dates, 3), "instrument_id": list("ABC") * 4,
                          "g0_amount_log": [1, 2, 3] * 4, "test_new": [1., np.nan, 5.] * 4,
                          "label_e2_net": [.0, .4, .6] * 4,
                          "next2_date": np.repeat(dates + pd.Timedelta(days=2), 3)})
    config = RankerConfig(n_estimators=3, n_jobs=1, max_depth=2, subsample=1, colsample_bytree=1)
    train = frame[frame["trade_date"].dt.year.lt(2026)]
    test = frame[frame["trade_date"].dt.year.eq(2026)]
    kwargs = {"first_prediction_year": 2026, "last_prediction_year": 2026, "config": config}
    base, audit_base = rolling_train_predict(train, test, tmp_path / "e0", features=["g0_amount_log"], **kwargs)
    args = {"features": ["g0_amount_log", "test_new"], "required_features": ["g0_amount_log"],
            "native_nan_features": ["test_new"], **kwargs}
    add, audit = rolling_train_predict(train, test, tmp_path / "add", **args)
    disturbed, _ = rolling_train_predict(train, test.assign(label_e2_net=-test["label_e2_net"]),
                                         tmp_path / "perturb", **args)
    pd.testing.assert_frame_equal(add, disturbed)
    assert len(add) == len(base) == 3
    assert audit["folds"][0]["train_rows"] == audit_base["folds"][0]["train_rows"] == 9


def test_phase_end_opens_without_next_quote_and_stress_moves_cash():
    bars = example().iloc[:3].rename_axis("trade_date").reset_index()
    bars["volume"] = 200_000
    bars["instrument_id"] = "000001.XSHE"
    dates = bars["trade_date"]
    pred = pd.DataFrame({"signal_date": [dates.iloc[1]], "instrument_id": ["000001.XSHE"],
                         "score": [1.], "allocation_multiplier": [1.]})
    config = round7_fixed_sleeve_config()
    default = run_local_fixed_sleeve_backtest(pred, bars, config=config)
    assert default["positions"].empty
    hook = {"allow_terminal_open": True}
    e0 = run_local_fixed_sleeve_backtest(pred, bars, config=config, validation_hooks=hook)
    adverse = run_local_fixed_sleeve_backtest(pred, bars, config=config,
                                            validation_hooks={**hook, "buy_extra_slippage_bps": 20})
    assert e0["trades"].empty and adverse["trades"].empty
    assert len(e0["positions"]) == 1 and e0["positions"]["trade_date"].iloc[0] == dates.iloc[2]
    assert pd.isna(e0["positions"]["planned_exit_date"].iloc[0])
    assert adverse["costs"]["entry_slippage_bps"].iloc[0] == pytest.approx(32.3)
    assert adverse["nav"]["total_asset"].iloc[-1] < e0["nav"]["total_asset"].iloc[-1]



def test_original_ticker_corrects_canonical_party_mapping(tmp_path, monkeypatch):
    date = pd.Timestamp("2023-01-03")
    listing = pd.DataFrame({
        "instrument_id": ["000001.XSHE", "833994.XBEI"],
        "symbol": ["000001", "833994"], "list_date": [date, date],
    })
    assigned_to_other_listing = pd.DataFrame({
        "capital_event_id": ["equ_shares_change:1"], "instrument_id": ["833994.XBEI"],
    })
    announcements = pd.DataFrame({
        "ID": [1], "TICKER_SYMBOL": ["000001"], "CHANGE_DATE": [date],
        "PUBLISH_DATE": [date], "FLOAT_SHARES": [100.],
    })
    partition = tmp_path / "announcements.parquet"
    announcements.to_parquet(partition, index=False)
    tables = {
        "instruments": listing, "share_capital": assigned_to_other_listing,
        "corporate_actions": pd.DataFrame(columns=["event_id", "instrument_id", "ex_date", "announced_at", "status"]),
        "special_treatment": pd.DataFrame(columns=["source_record_id", "instrument_id", "effective_from", "effective_to", "known_at"]),
    }
    monkeypatch.setattr(data, "share_sources", lambda old, new: [partition])
    monkeypatch.setattr(data, "table", lambda _, name, **kwargs: tables[name].copy())
    events, _, _, _, review = data.reference_tables(None, None)
    assert set(events) == {"000001.XSHE"}
    assert review["events_corrected_to_announced_security"] == 1
    shares = circulating_shares(pd.date_range(date, periods=2), events["000001.XSHE"])
    assert np.isnan(shares[0]) and shares[1] == 100.
