"""Inputs covering split adjustment, next-session maturity, suspension and missing history."""

import pandas as pd
import numpy as np
import pytest
from simple_daily import calculate, FIELDS, KEYS


def fixture():
    days = pd.bdate_range("2016-01-04", periods=254)
    frame = pd.DataFrame(
        dict(
            trade_date=days,
            instrument_id="x",
            high=12.0,
            open=10.0,
            close=10.0,
            pre_close=10.0,
            amount=1.0,
            paused=False,
            limit_up=11.0,
            adjustment_factor=1.0,
        )
    )
    frame.loc[[9, 130, 249, 250], "close"] = 11.0
    frame.loc[[10, 131, 250, 251], "open"] = [10.0, 10.5, 11.0, 15.0]
    return days, frame


def values(d, f):
    return calculate(f, f.loc[[250], KEYS], d)[FIELDS].iloc[0].to_numpy()


def test_exact_windows_and_truncated_replay():
    d, f = fixture()
    f.loc[245:249, "amount"] = 2.0
    f.loc[250, "amount"] = 9999.0
    f.loc[129, "high"] = 1000.0
    f.loc[250, "high"] = 1000.0
    assert values(d, f) == pytest.approx([2, 0.05, 11 / 12 - 1, 120 / 65])
    assert np.array_equal(values(d, f), values(d[:251], f.loc[:250]))
    f.loc[251:, "open"] = 9999.0
    assert values(d, f)[1] == pytest.approx(0.05)


def test_no_skip_over_suspension_or_partial_history():
    d, f = fixture()
    f.loc[131, "paused"] = True
    f.loc[10, "paused"] = True
    assert values(d, f)[1] == pytest.approx(0.1)
    assert np.isnan(values(d, f.drop(index=228))).all()
    f.loc[:249, "close"] = 10.0
    a = values(d, f)
    assert a[0] == 0 and np.isnan(a[1])


def test_price_scale_and_split():
    d, f = fixture()
    f.loc[:249, "adjustment_factor"] = 2.0
    assert values(d, f)[2] == pytest.approx(11 / 24 - 1)
    f.loc[250, "adjustment_factor"] = 2.0
    assert values(d, f)[2] == pytest.approx(11 / 12 - 1)
