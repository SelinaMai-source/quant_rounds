"""Numerical definition of intraday dispersion and the pre-event neighborhood."""

import numpy as np
import pandas as pd
from costs51 import cost
from prepare51 import only_spread
from context51 import board


def test_turnover_dispersion_is_weighted_by_volume():
    price = np.tile([10.0, 12.0], (2, 120))
    volume = np.tile([3.0, 1.0], (2, 120))
    volume[1] = 0.0
    inputs = [
        price,
        price,
        price,
        price,
        volume,
        volume * price,
        np.array([12.0, 12.0]),
    ]
    full = cost(*inputs).price_cost_spread
    assert np.isclose(full.iloc[0], np.sqrt(0.75) / 10.5)
    assert pd.isna(full.iloc[1])
    pd.testing.assert_series_equal(
        only_spread(*inputs).price_cost_spread, full, check_exact=True
    )
    inputs[4] = volume * 100
    inputs[5] = inputs[4] * price
    np.testing.assert_allclose(only_spread(*inputs).price_cost_spread, full)


def test_pre_event_correlation_has_no_contemporaneous_return():
    r = np.random.default_rng(874).normal(0, 0.01, (5, 61))
    amt = np.ones_like(r)
    z = board(range(5), r, r * 0.5, amt)
    r[:, -1] += np.arange(5)
    changed = board(range(5), r, r * 0.5, amt)
    np.testing.assert_allclose(changed[:, :4], z[:, :4])
    assert not np.array_equal(changed[:, 4], z[:, 4])
