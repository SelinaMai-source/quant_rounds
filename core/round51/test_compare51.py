"""Score-path invariants, event clocks and a degenerate paired bootstrap."""

import numpy as np
import pandas as pd
import pytest
from additive51 import blend
from proof51 import joint_bootstrap
from pressure51 import indicators


def test_single_term_preserves_parent_and_handles_missing_values():
    parent = np.array([[0.9, 0.3, 0.4, 0.8, 0.7, 0.9]] * 4)
    values = np.array([2.0, 1.0, np.nan, 2.0, 2.0, np.nan])
    days = np.array([1, 1, 1, 2, 2, 2])
    out = blend(parent, values, days, -1)
    assert out[0, 0] < parent[0, 0] and out[0, 1] > parent[0, 1]
    assert np.array_equal(out[:, 2:], parent[:, 2:])
    np.testing.assert_allclose((out - parent).sum(1), 0.0, atol=1e-14)
    with pytest.raises(ValueError):
        blend(parent, values, days, 0)
    np.testing.assert_allclose(blend(parent, values * 3, days, -1), out)


def test_changes_to_another_day_do_not_affect_order():
    r = np.array([[0.9, 0.3, 0.4, 0.8, 0.7, 0.9]] * 4)
    v = np.array([2.0, 1.0, 10.0, 1.0, 2.0, 5.0])
    d = np.array([1, 1, 1, 2, 2, 2])
    before = blend(r, v, d, -1)
    v[3:] = np.arange(3)[::-1]
    np.testing.assert_array_equal(before[:, :3], blend(r, v, d, -1)[:, :3])


def test_same_assets_have_zero_paired_uncertainty():
    z = np.random.default_rng(51).normal(0.0005, 0.01, (3, 56))
    nav = np.cumprod(1 + z, axis=1)
    ci = joint_bootstrap(
        np.vstack([nav, nav]), pd.bdate_range("2019-01-01", periods=56), draws=100
    )
    assert ci == {"annual": [0.0, 0.0], "sharpe": [0.0, 0.0]}


def test_pre_event_features_do_not_use_signal_day_high_or_cash():
    a = np.linspace(30.0, 36.0, 21)[None, :]

    def snapshot(high, cash):
        return indicators(a, high, a - 1, a + 0.1, a - 0.2, cash)

    cash = a * 10
    hi = a + 1
    left = snapshot(hi, cash)
    cash[0, -1] *= 3
    hi[0, -1] *= 2
    right = snapshot(hi, cash)
    for k in [
        "late_chasers",
        "liquidity_slope",
        "closing_recovery",
        "down_cash_fraction",
        "overnight_reversal",
    ]:
        np.testing.assert_equal(left[k], right[k])
