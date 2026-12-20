"""Numerical and date-boundary checks on generated ranked panels."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from core.round44.native import HEADS
from core.round46 import ridge as r


def sample(head):
    dates = [pd.Timestamp(year, month, 5) for year in range(2015, 2021)
             for month in (2, 4, 8, 11)]
    index = pd.MultiIndex.from_product([dates, list("abcdefghi")], names=r.KEYS)
    rng = np.random.default_rng(46017)
    raw = pd.DataFrame(rng.normal(size=(len(index), 3)), columns=r.FEATURES, index=index)
    raw.loc[index.get_level_values(0).year < 2018, r.FEATURES[1]] = np.nan
    frame = index.to_frame(index=False)
    for key in head.features:
        frame[key] = rng.normal(size=len(index))
    frame[head.features[2]] = frame[head.features[0]]  # rank-deficient design
    frame["d1_open_gap"] = np.tile([-.02, -.01, .01, .02, 0., .03, .04, .05, .02], len(dates))
    frame[head.target] = raw.iloc[:, 0].to_numpy() + .7*frame[head.features[0]]
    frame[head.label_end_column] = frame.trade_date + pd.Timedelta(days=3)
    frame.loc[frame.trade_date.eq("2017-11-05"), head.label_end_column] = pd.Timestamp(2018, 1, 1)
    fc = frame.loc[frame.trade_date.dt.year.ge(2018), r.KEYS+list(head.features)]
    raw.loc[(pd.Timestamp("2019-04-05"), "c"), r.FEATURES[0]] = np.nan
    raw.loc[(pd.Timestamp("2019-04-05"), "d"), :] = np.nan
    return raw, frame, fc


def direct(head, frame, fc, raw, year):
    # Separate least-squares projections and a library ridge estimator serve
    # as an independent check on the cached pseudoinverse and normal equations.
    fit = r.fit_panel(head, frame, year)
    fit = fit.loc[fit.d1_open_gap >= -.01].set_index(r.KEYS)
    test = fc.loc[fc.trade_date.dt.year.eq(year) & fc.d1_open_gap.ge(-.01)].set_index(r.KEYS)

    def centered(x):
        ranks = x.groupby(level=0).rank(pct=True)
        return (ranks-ranks.groupby(level=0).transform("mean")).fillna(0.).to_numpy()

    x = centered(fit[list(head.features)])
    y = centered(fit[head.target])
    z = centered(raw.reindex(fit.index))
    f = centered(test[list(head.features)])
    g = centered(raw.reindex(test.index))
    projection = np.linalg.lstsq(x, z, rcond=1e-10)[0]
    y = y-x @ np.linalg.lstsq(x, y, rcond=1e-10)[0]
    model = Ridge(alpha=100., fit_intercept=False, solver="svd").fit(z-x@projection, y)
    residual = g - f@projection
    residual[raw.reindex(test.index).isna().to_numpy()] = 0.
    return pd.Series(model.predict(residual), index=test.index, name="delta")


@pytest.mark.parametrize("name", ["five", "ten"])
def test_rolling_ridge_matches_independent_solver_on_eligible_keys(monkeypatch, name):
    head = HEADS[name]
    raw, frame, fc = sample(head)
    end = pd.Timestamp("2020-11-05")
    designs = r._designs(head, frame, fc, end)
    monkeypatch.setattr(r, "_vintage", lambda h: "test")
    monkeypatch.setattr(r, "_original", lambda h, cutoff, _: designs)
    assert len(designs) == 3 and not designs[0].x.flags.writeable
    assert pd.Timestamp("2017-11-05") not in designs[0].fit_keys.get_level_values(0)
    original = raw.copy()
    actual = r.fold(head, raw, end)
    pd.testing.assert_frame_equal(original, raw)
    expected = pd.concat([direct(head, frame, fc[fc.trade_date < end], raw, year)
                          for year in (2018, 2019, 2020)])
    pd.testing.assert_series_equal(actual, expected, atol=1e-12, rtol=1e-12)
    assert actual.index.get_level_values(0).max() < end
    assert "a" not in actual.index.get_level_values(1) and "b" in actual.index.get_level_values(1)
    assert actual.loc[pd.Timestamp("2019-04-05"), "d"] == 0
    assert r.fold(head, raw * np.nan, end).eq(0.).all()
    shifted = raw.copy()
    shifted.loc[shifted.index.get_level_values(0).year >= 2020] *= -1.
    revised = r.fold(head, shifted, end)
    old = actual.index.get_level_values(0).year < 2020
    pd.testing.assert_series_equal(actual.loc[old], revised.loc[old], check_exact=True)
    assert not actual.loc[~old].equals(revised.loc[~old])


def test_strict_registered_columns_and_history():
    head = HEADS["ten"]
    raw, _, _ = sample(head)
    for wrong in (raw.iloc[:, ::-1], raw.assign(other=1.), raw.iloc[:, :2]):
        with pytest.raises(ValueError, match="three registered"):
            r.fold(head, wrong, r.CUT)
    with pytest.raises(ValueError, match="cutoff"):
        r.fold(head, raw, r.CUT + pd.Timedelta(days=1))
    raw.iloc[0, 1] = 0.
    with pytest.raises(ValueError, match="release window"):
        r.fold(head, raw, r.CUT)


def test_forecast_loader_does_not_request_outcomes(monkeypatch):
    head = HEADS["ten"]
    _, frame, fc = sample(head)
    cutoff = pd.Timestamp("2020-11-05")

    def load(path, *, columns, filters):
        if path.name.endswith("_train.parquet"):
            assert (head.label_end_column, "<", pd.Timestamp("2020-01-01")) in filters
            return frame[columns]
        assert head.target not in columns and head.label_end_column not in columns
        if path.name.endswith("_base.parquet"):
            assert ("signal_date", "<", cutoff) in filters
            return fc.rename(columns={"trade_date": "signal_date"})[columns]
        assert ("trade_date", "<", cutoff) in filters
        return fc[columns]

    monkeypatch.setattr(r.pd, "read_parquet", load)
    _, candidates = r._load(head, cutoff)
    assert set(candidates.columns) == set(r.KEYS+list(head.features))
