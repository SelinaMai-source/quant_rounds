"""Controlled exchange-calendar examples, with no access to realized labels."""

import numpy as np
import pandas as pd
import pytest

from core.round41 import daily

D = 125


def _sample():
    days = pd.bdate_range("2017-09-01", periods=D + 4)
    bars = pd.DataFrame(
        {
            "trade_date": days,
            "instrument_id": "A.XSHE",
            "paused": False,
            "close": 10.0,
            "pre_close": 10.0,
            "volume": 100.0,
            "amount": 1000.0,
            "open": 10.0,
            "low": 8.0,
            "high": 12.0,
            "limit_up": 11.0,
            "adjustment_factor": 1.0,
            "close_post": 10.0,
        }
    )
    bars.loc[D, ["close", "close_post"]] = 11.0
    keys = bars.loc[[D], daily.KEY]
    return keys, bars, days


def _one(keys, bars, days):
    return daily.compute(keys, bars, days)[0].iloc[0]


def test_units_current_close_and_zero_volatility():
    keys, bars, days = _sample()
    u = daily.unit_audit(bars)
    assert u["amount_per_share_in_low_high_half_tick"] == len(bars)
    assert u["amount_per_share_div_100_in_low_high_half_tick"] == 0
    x = _one(keys, bars, days)
    assert x.fb_close_to_vwap == pytest.approx(0.1)
    assert np.isnan(x.pre_limit_vcp_ratio)
    assert np.isnan(x.hist_limit_premium_120d)
    with pytest.raises(ValueError, match="units"):
        daily.unit_audit(bars.assign(volume=bars.volume / 100))


def test_adjustment_overhang_boundaries_strict_and_halt():
    keys, bars, days = _sample()
    # D is a 2-for-1 split. Unadjusted historical VWAP of 10 is below the adjusted limit of 11.
    bars.loc[D, ["pre_close", "close", "limit_up", "adjustment_factor"]] = [5.0, 5.5, 5.5, 2.0]
    bars.loc[D - 61, "amount"] = 1200.0
    bars.loc[D - 60, "amount"] = 1200.0
    bars.loc[D - 2, "amount"] = 1100.0
    bars.loc[D - 1, "amount"] = 1200.0
    bars.loc[D - 1, "paused"] = True
    x = _one(keys, bars, days)
    assert x.chip_overhang_60d == pytest.approx(1200.0 / (1200.0 + 1100.0 + 57 * 1000.0))
    bars.loc[D, "amount"] = 9999999.0
    assert _one(keys, bars, days).chip_overhang_60d == x.chip_overhang_60d
    assert np.isnan(_one(keys, bars.drop(D - 4), days).chip_overhang_60d)
    bars.loc[D, "adjustment_factor"] = 1.0
    assert np.isnan(_one(keys, bars, days).chip_overhang_60d)


def test_vcp_lag_sample_std_and_break_on_suspension():
    keys, bars, days = _sample()
    r = np.linspace(-0.02, 0.02, 20)
    last = 10 * np.cumprod(1 + r)
    bars.loc[D - 20 : D - 1, "pre_close"] = np.r_[10.0, last[:-1]]
    for k in ["close", "close_post"]:
        bars.loc[D - 20 : D - 1, k] = last
    expected = np.std(r[-5:], ddof=1) / np.std(r, ddof=1)
    assert _one(keys, bars, days).pre_limit_vcp_ratio == pytest.approx(expected)
    bars.loc[D, "close"] = 25.0
    assert _one(keys, bars, days).pre_limit_vcp_ratio == pytest.approx(expected)
    bars.loc[D - 19, "paused"] = True
    assert np.isnan(_one(keys, bars, days).pre_limit_vcp_ratio)


def test_premium_window_and_no_postponed_open_even_with_nonzero_halt_volume():
    keys, bars, days = _sample()
    for e, gap in [(D - 121, 0.3), (D - 120, 0.07), (D - 30, 0.4), (D - 1, -0.01), (D, 0.8)]:
        bars.loc[e, ["close", "close_post", "limit_up"]] = 11.0
        bars.loc[e + 1, ["pre_close", "open"]] = [11.0, 11.0 * (1 + gap)]
    bars.loc[D - 120, ["close", "close_post", "limit_up"]] = 12.0
    bars.loc[D - 119, ["pre_close", "open"]] = [12.0, 12.0 * 1.07]
    bars.loc[D - 29, "paused"] = True
    bars.loc[D - 28, "open"] = 11.5
    bars.loc[D, ["limit_up", "close", "close_post"]] = 12.0
    out, audit = daily.compute(keys, bars, days)
    assert out.hist_limit_premium_120d.iloc[0] == pytest.approx(0.03)
    assert audit["premium_event_instances"] == 3
    assert audit["premium_usable_instances"] == 2
    # A split at D changes the raw opening but preserves the ex-reference return.
    bars.loc[D, ["pre_close", "open", "adjustment_factor", "close", "limit_up"]] = [
        5.5,
        5.5 * 0.99,
        2.0,
        6.0,
        6.0,
    ]
    assert _one(keys, bars, days).hist_limit_premium_120d == pytest.approx(0.03)


def test_invariant_to_prefix_cut_and_future_perturbation():
    keys, bars, days = _sample()
    original, _ = daily.compute(keys, bars, days)
    bars.loc[D + 1 :, daily.ADJ + ["amount", "volume", "open", "close"]] = 99999.0
    later, _ = daily.compute(keys, bars.iloc[::-1], days)
    cutoff, _ = daily.compute(keys, bars[: D + 1], days[: D + 1])
    pd.testing.assert_frame_equal(original, later)
    pd.testing.assert_frame_equal(original, cutoff)


def test_preserves_all_keys_and_rejects_duplicates_or_late_dates():
    keys, bars, days = _sample()
    both = pd.concat([keys, keys.assign(instrument_id="B.XSHG")])
    out, audit = daily.compute(both, bars, days)
    assert out.instrument_id.tolist() == ["A.XSHE", "B.XSHG"]
    assert out.iloc[1][daily.FEATURES].isna().all()
    assert audit["missing_current_bars"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        daily.compute(keys, pd.concat([bars, bars]), days)
    with pytest.raises(ValueError, match="development"):
        daily.compute(pd.concat([keys, keys]), bars, days)
    with pytest.raises(ValueError, match="development"):
        daily.compute(keys.assign(trade_date=daily.END + pd.Timedelta(days=1)), bars, days)
    with pytest.raises(ValueError, match="market calendar"):
        daily.compute(
            keys, bars, days.append(pd.DatetimeIndex([daily.END + pd.Timedelta(days=1)]))
        )


def test_only_filtered_key_projection_permitted(monkeypatch):
    class StopRead(Exception):
        pass

    def capture(_, *, columns, filters):
        assert columns == ["trade_date", "instrument_id"]
        assert filters == [("trade_date", ">=", daily.START), ("trade_date", "<=", daily.END)]
        raise StopRead

    monkeypatch.setattr(daily.pq, "read_table", capture)
    with pytest.raises(StopRead):
        daily.read_inputs()
