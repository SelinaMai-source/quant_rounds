"""Numerical checks for the frozen Round29 time and rank contracts."""

import numpy as np
import pytest

from core.round29.factors import ols, pre_event, salience


def dataset():
    gen = np.random.default_rng(17)
    n = 525
    r = gen.normal(.001, .02, n)
    t = gen.uniform(.003, .195, n)
    m = gen.normal(.0, .02, n)
    attention = gen.uniform(.02, .08, n)
    cap = gen.uniform(1e8, 1e10, n)
    return r, t, t.copy(), m, attention, cap


def test_all_features_end_d_minus_one_and_lmsw_responds_to_last_response():
    args = dataset()
    end = 495
    prior = pre_event(*args, [end])[0]
    changed = [x.copy() for x in args]
    for arr in changed:
        arr[end:] *= 100
    assert pre_event(*changed, [end])[0] == prior
    changed[0][end - 1] += .20
    revised = pre_event(*changed, [end])[0]
    assert revised["r29_lmsw_c2_252"] != prior["r29_lmsw_c2_252"]


def test_ols_returns_original_units_and_rejects_collinearity_or_missing_pairs():
    gen = np.random.default_rng(42)
    x, z = gen.normal(size=(2, 80))
    y = 1 + 4 * x + .002 * z
    b, c, status = ols(y, x, z, 50)
    assert (b, c) == pytest.approx((4., .002))
    assert status == "OK"
    assert ols(y, x, x, 50)[2] == "RANK_DEFICIENT"
    x[:40] = np.nan
    assert ols(y, x, z, 50)[2] == "INSUFFICIENT_VALID"


def test_salience_ties_are_equal_weights_and_missing_day_is_invalid():
    r = np.linspace(-.08, .07, 10)
    assert salience(r, r) == pytest.approx(0., abs=1e-15)
    m = r.copy()
    m[3] = np.nan
    assert np.isnan(salience(r, m))


def test_constant_positive_turnover_has_zero_cv_without_filling_missing_days():
    r, t, nt, m, attention, cap = dataset()
    t[:] = nt[:] = .025
    nt[490:495] = np.nan
    row = pre_event(r, t, nt, m, attention, cap, [495])[0]
    assert row["r29_pre_turnover_cv20"] == pytest.approx(0., abs=1e-15)
    nt[489] = np.nan
    row = pre_event(r, t, nt, m, attention, cap, [495])[0]
    assert row["G4_status"] == "INSUFFICIENT_VALID_TURNOVER"
