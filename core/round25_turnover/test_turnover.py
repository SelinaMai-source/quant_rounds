"""Synthetic fixtures for the independent turnover supplement."""

import numpy as np
import pandas as pd
import pytest

from .analysis import holm, inference
from .inputs import available, baseline
from .signals import CODES, DAY, NAME, concentration, order, rerank, residuals


def history():
    return pd.DataFrame(
        {
            "trade_date": pd.bdate_range("2020-01-01", periods=26).delete(10),
            NAME: "A",
            "turnover_rate": [0.1] * 19 + [0.2] + [0.1] * 5,
        }
    )


def test_active_observations_current_day_and_scale():
    f = history()
    x = concentration(f)
    assert x.TSC20.iloc[:19].isna().all()
    assert x.TSC20.iloc[19] == pytest.approx(-20 * 2 / 21)
    assert x.HHI20.iloc[19] == pytest.approx(-23 / 441)
    y = concentration(
        f.assign(turnover_rate=f.turnover_rate * 100).sample(frac=1.0, random_state=1)
    )
    pd.testing.assert_frame_equal(x, y)


def test_future_perturbation_and_stock_boundaries():
    f = history()
    y = f.copy()
    y.loc[21:, "turnover_rate"] = 100.0
    frames = [y, f.assign(instrument_id="B", turnover_rate=0.0)]
    observed = concentration(pd.concat(frames))
    pd.testing.assert_frame_equal(
        observed.iloc[:21], concentration(f.iloc[:21]), check_exact=True
    )
    assert observed[observed[NAME] == "B"].HHI20.isna().all()
    with pytest.raises(ValueError):
        concentration(pd.concat([f, f]))


@pytest.mark.parametrize("bad", [np.nan, -1.0, np.inf])
def test_invalid_day_breaks_window_without_backfill(bad):
    f = history()
    f.loc[10, "turnover_rate"] = bad
    assert concentration(f).TSC20.isna().all()


def test_vendor_visibility_and_query_bounds(monkeypatch):
    f = history().iloc[:3].copy()
    f["available_at"] = f.trade_date
    f.loc[1, "available_at"] += pd.Timedelta(days=1)
    f.loc[2, "available_at"] = pd.NaT
    assert available(f).tolist() == [True, False, False]

    def outside(_, columns, filters):
        assert filters == [
            ("signal_date", ">=", pd.Timestamp("2018-01-01")),
            ("signal_date", "<=", pd.Timestamp("2023-12-31")),
        ]
        return pd.DataFrame({"signal_date": [pd.Timestamp("2024-01-01")]})

    monkeypatch.setattr(pd, "read_parquet", outside)
    with pytest.raises(ValueError):
        baseline("predictions", ["signal_date"])


def test_constant_short_and_orthogonal_cross_sections():
    frame = pd.DataFrame(
        {DAY: 1, "TSC20": [1.0, 4.0, 2.0, 5.0, 3.0], "HHI20": [2.0, 3.0, 1.0, 4.0, 5.0]}
    )
    r = residuals(frame)
    assert r.notna().all() and abs(r.mean()) < 1e-14
    assert abs(r @ frame.HHI20.rank(pct=True)) < 1e-14
    for bad in [
        frame.iloc[:2],
        frame.assign(HHI20=1.0),
        frame.assign(TSC20=frame.HHI20),
        frame.assign(TSC20=np.nan),
    ]:
        assert residuals(bad).isna().all()


def slots():
    n = 32
    return pd.DataFrame(
        {
            DAY: pd.Timestamp("2022-01-03"),
            NAME: [f"name{i:02d}" for i in range(n)],
            "score": np.arange(n, 0, -1, dtype=float),
            "allocation_multiplier": np.arange(n, dtype=float) / n,
            "signal": np.arange(n, dtype=float),
        }
    )


def test_fixed_budget_and_missing_frozen_rank_across_dates():
    f = slots()
    f.loc[0, "signal"] = 30.5
    f.loc[1, "signal"] = 100.0
    f.loc[6, "signal"] = np.nan
    second = slots().assign(signal_date=pd.Timestamp("2022-01-04"), signal=np.nan)
    joined = pd.concat([f, second], ignore_index=True)
    z, audit = rerank(joined.sample(frac=1.0, random_state=5), "signal")
    assert z.loc[6, NAME] == f.loc[6, NAME]
    assert not audit.loc[32:, "changed"].any()
    pd.testing.assert_frame_equal(
        z[[DAY, "score", "allocation_multiplier"]],
        joined[[DAY, "score", "allocation_multiplier"]],
    )
    f.loc[0, "signal"] = 0.0
    z, _ = rerank(f, "signal")
    assert z.loc[0, NAME] == f.loc[1, NAME]
    assert order(z)[NAME].is_unique


def test_tie_safe_missing_rank():
    f = slots()
    f.loc[1, "signal"] = np.nan
    f.loc[2, "score"] = f.loc[1, "score"]
    f.loc[2, "signal"] = 100.0
    z, audit = rerank(f, "signal")
    assert audit.tie_fallback.all()
    assert z[NAME].equals(f[NAME])


def test_holm_and_common_draws():
    np.testing.assert_allclose(holm([0.05, 0.01, 0.11]), [0.10, 0.03, 0.11])
    with pytest.raises(ValueError):
        holm([0.0, np.nan])
    series = np.random.default_rng(30).normal(0.0, 0.01, 100)
    f = pd.DataFrame({k: series for k in ("V5", *CODES)})
    r = inference(f, draws=201)
    assert r.holm.eq(1.0).all() and r.low.eq(0.0).all() and r.high.eq(0.0).all()
    pd.testing.assert_frame_equal(inference(f, draws=201), r)
    with pytest.raises(ValueError):
        inference(f.iloc[:40])
