"""Synthetic annual folds only. No production account or external files."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from core.round45 import hf


@pytest.fixture
def sample(monkeypatch):
    dates = pd.DatetimeIndex(
        [pd.Timestamp(y, month, 5) for y in range(2015, 2020) for month in (2, 5, 7, 10)]
    )
    names = list("abcdef")
    index = pd.MultiIndex.from_product([dates, names], names=hf.KEYS)
    n = len(names)
    count = len(dates)
    signal = np.tile(np.arange(n, dtype=float), count)
    raw = pd.DataFrame({name: signal.copy() for name in hf.FEATURES}, index=index)
    raw.loc[raw.index.get_level_values(0).year < 2018, hf.FEATURES[-2:]] = np.nan
    raw.iloc[0, 1] = np.nan
    frame = index.to_frame(index=False)
    for i, c in enumerate(hf.HEAD.features):
        frame[c] = 1000.0 * (i + 1) - signal
    frame[hf.TARGET] = (signal - 2.5) / 100
    frame[hf.MATURITY] = frame.trade_date + pd.Timedelta(days=2)
    # This return is not known in the first annual fit.
    frame.loc[frame.trade_date.eq(pd.Timestamp("2017-10-05")), hf.MATURITY] = pd.Timestamp(
        "2018-01-01"
    )
    frame.loc[0, hf.HEAD.features[0]] = np.nan
    forecast = (
        frame.loc[frame.trade_date.dt.year >= 2018].sort_values(hf.KEYS).reset_index(drop=True)
    )
    base = forecast[hf.KEYS].rename(columns={"trade_date": "signal_date"}).assign(score=123.0)
    base = base.sample(frac=1, random_state=7).reset_index(drop=True)
    panels = (frame, forecast, base)

    def folds(head, values):
        assert values is panels
        for year in (2018, 2019):
            fit = hf.native.baseline.fit_panel(head, frame, year)
            selected = forecast[forecast.trade_date.dt.year == year].reset_index(drop=True)
            yield year, fit, selected

    monkeypatch.setattr(hf.native, "_head_panel", lambda head: panels)
    monkeypatch.setattr(hf.native, "_folds", folds)
    return raw, panels


def test_real_estimators_use_only_seven_inputs_and_locked_folds(sample):
    raw, (training, forecast, base) = sample
    original = raw.copy()
    preds, proof = hf.train(raw, workers=2)
    json.dumps(proof, allow_nan=False)
    assert list(preds) == hf.native.PRED
    pd.testing.assert_frame_equal(preds[hf.SIG], base[hf.SIG])
    pd.testing.assert_frame_equal(raw, original)
    assert preds.score.between(0, 1).all() and preds.score.nunique() > 1
    assert [r["year"] for r in proof] == [2018, 2019]
    for row in proof:
        assert row["actual_features"] == hf.FEATURES and len(row["actual_features"]) == 7
        assert not set(row["actual_features"]).intersection(hf.HEAD.features)
        assert row["training_rows"] == len(
            hf.native.baseline.fit_panel(hf.HEAD, training, row["year"])
        )
        assert row["prediction_rows"] == len(forecast) // 2
        assert row["parameters"]["max_depth"] == 2 and row["rank_n_bins"] == 10
        assert row["parameters"]["subsample"] == row["parameters"]["colsample_bytree"] == 1.0
        assert (
            row["label"] == "label_exit_rule_net"
            and row["maturity_column"] == "actual_exit_date"
        )
        assert row["status"] == "TRAINED" and row["seed_rank_invariance"]
        assert row["seeds"] == [17, 42, 73, 101, 202] and len(row["model_hashes"]) == 5
        assert row["train_start"] == row["year"] - 3 and row["train_end"] == row["year"] - 1
        assert pd.Timestamp(row["max_label_maturity"]) < pd.Timestamp(row["year"], 1, 1)
    assert proof[0]["training_rows"] == 65
    assert proof[0]["training_observed"][hf.FEATURES[-1]] == 0
    assert proof[1]["training_observed"][hf.FEATURES[-1]] == 24


def test_future_refit_stability_and_no_original_scores_in_trees(sample):
    raw, (fit, forecast, base) = sample
    first, a = hf.train(raw, workers=1)
    # Neither forecast labels, original scores nor finite original feature
    # levels should enter the trees once native eligibility is established.
    base["score"] = -987.0
    forecast[hf.TARGET] = 999.0
    fit[list(hf.HEAD.features)] *= 2
    shifted = raw.copy()
    shifted.loc[shifted.index.get_level_values("trade_date").year == 2019] *= -1
    later, b = hf.train(shifted, workers=2)
    old = first.signal_date.dt.year == 2018
    pd.testing.assert_frame_equal(first.loc[old], later.loc[old], check_exact=True)
    assert a[0] == b[0]
    assert a[1]["training_values_sha256"] == b[1]["training_values_sha256"]
    assert a[1]["forecast_values_sha256"] != b[1]["forecast_values_sha256"]
    assert not first.loc[~old, "score"].equals(later.loc[~old, "score"])


def test_all_missing_exposes_no_scores_or_estimators(sample, monkeypatch):
    raw, (_, _, base) = sample
    monkeypatch.setattr(
        hf.xgb, "XGBRanker", lambda **kwargs: pytest.fail("No estimator for blank input")
    )
    blank, proof = hf.train(raw * np.nan, workers=3)
    assert blank.score.isna().all()
    pd.testing.assert_frame_equal(blank[hf.SIG], base[hf.SIG])
    assert all(r["status"] == "ALLNAN" and not r["seeds"] for r in proof)


def test_noncausal_maturity_and_unsorted_groups_blocked(sample):
    raw, panels = sample
    year, fit, forecast = next(hf.native._folds(hf.HEAD, panels))
    with pytest.raises(ValueError, match="ordered"):
        hf._job(year, fit.iloc[::-1], forecast, raw)
    fit.loc[0, hf.MATURITY] = pd.Timestamp(year, 1, 1)
    with pytest.raises(ValueError, match="matured"):
        hf._job(year, fit, forecast, raw)


def test_column_order_date_domain_and_native_mask_protection(sample):
    raw, _ = sample
    with pytest.raises(ValueError, match="seven"):
        hf.train(raw[raw.columns[::-1]], 1)
    with pytest.raises(ValueError, match="seven"):
        hf.train(raw.assign(eighth=1.0), 1)
    with pytest.raises(ValueError, match="factor keys"):
        hf.train(pd.concat([raw, raw]), 1)
    with pytest.raises(ValueError, match="eligible key"):
        hf.train(raw.iloc[:-1], 1)
    with pytest.raises(ValueError, match="workers"):
        hf.train(raw, 0)
    raw.iloc[0, -1] = 0.0
    with pytest.raises(ValueError, match="release window"):
        hf.train(raw, 1)
