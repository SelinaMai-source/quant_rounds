"""Regression tests for tie-aware diagnostics and exact native sizing hooks."""

import numpy as np
import pandas as pd
import pytest

from core.local_executor import round7_fixed_sleeve_config, run_local_fixed_sleeve_backtest
from core.round28_1.diagnostics import tie_quintile


def test_equal_factor_values_share_one_bin_after_reordering():
    values = pd.Series([.0, 1., .0, .0, 3., 2., .0, .0, 1.], index=list("ABCDEFGHI"))
    first = tie_quintile(values)
    shuffled = tie_quintile(values.sample(frac=1, random_state=17)).sort_index()
    pd.testing.assert_series_equal(first.sort_index(), shuffled)
    assert first.loc[values.eq(0)].nunique() == 1


def test_sizing_trace_defines_pre_cash_fraction_and_accepts_real_zero():
    dates = pd.bdate_range("2026-01-05", periods=4)
    bars = pd.DataFrame({"trade_date": dates, "instrument_id": "000001.XSHE", "open": 10., "high": 10.5,
                         "low": 9., "close": 10., "pre_close": 10., "paused": False, "volume": 100_000,
                         "limit_up": 11., "limit_down": 9.})
    scores = pd.DataFrame({"signal_date": [dates[0]], "instrument_id": ["000001.XSHE"], "score": [1.],
                           "allocation_multiplier": [.5]})
    config = round7_fixed_sleeve_config()
    result = run_local_fixed_sleeve_backtest(scores, bars, config=config,
                                             validation_hooks={"trace_sizing": True, "allow_terminal_open": True})
    row = result["sizing"].iloc[0]
    assert row["target_fraction"] == pytest.approx(.15)
    assert row["target_budget"] == pytest.approx(45_000)
    key = (dates[1], int(row["sleeve_id"]), int(row["selection_rank"]))
    replay = run_local_fixed_sleeve_backtest(scores, bars, config=config,
                                            validation_hooks={"trace_sizing": True, "sizing_fractions": {key: 0.}})
    assert replay["sizing"]["target_budget"].iloc[0] == 0
    assert "insufficient_cash_lot" in set(replay["rejections"]["reason"])
    assert np.allclose(replay["nav"]["total_asset"], 300_000)
    with pytest.raises(KeyError):
        run_local_fixed_sleeve_backtest(scores, bars, config=config, validation_hooks={"sizing_fractions": {}})
