"""Synthetic two-column ranking tests without real labels or account execution."""
import json

import numpy as np
import pandas as pd
import pytest

from core.round45 import hf as previous
from core.round46 import hf


@pytest.fixture
def sample(monkeypatch):
    dates = [pd.Timestamp(y, m, 5) for y in range(2015, 2020) for m in (1, 4, 7, 10)]
    index = pd.MultiIndex.from_product([dates, list("abcdefgh")], names=hf.KEYS)
    signal = np.tile(np.arange(8.), len(dates))
    raw = pd.DataFrame(dict(zip(hf.FEATURES, [signal, -signal], strict=True)), index=index)
    raw.loc[index.get_level_values(0).year < 2018, hf.FEATURES[1]] = np.nan
    fit = index.to_frame(index=False)
    for field in hf.HEAD.features:
        fit[field] = 100. - signal
    fit[hf.TARGET] = (signal-4.) / 100
    fit[hf.MATURITY] = fit.trade_date + pd.Timedelta(days=2)
    fit.loc[fit.trade_date.eq("2017-10-05"), hf.MATURITY] = pd.Timestamp("2018-01-01")
    fit.loc[0, hf.HEAD.features[0]] = np.nan
    fc = fit.loc[fit.trade_date.dt.year >= 2018].reset_index(drop=True)
    base = fc[hf.KEYS].rename(columns={"trade_date": "signal_date"}).assign(score=9.)
    base = base.sample(frac=1, random_state=17).reset_index(drop=True)
    native = hf.native

    class Fixture:
        def __getattr__(self, key):
            return getattr(native, key)

        def _head_panel(self, head):
            return fit, fc, base

        def _folds(self, head, panels):
            for y in (2018, 2019):
                training = native.baseline.fit_panel(head, fit, y)
                yield y, training, fc.loc[fc.trade_date.dt.year.eq(y)].reset_index(drop=True)

    monkeypatch.setattr(hf, "native", Fixture())
    return raw, fit, fc, base


def test_two_features_on_mature_masks_and_all_seeds(sample):
    raw, _, _, base = sample
    copy, old_features = raw.copy(), list(previous.FEATURES)
    scores, log = hf.train(raw, workers=2)
    json.dumps(log, allow_nan=False)
    pd.testing.assert_frame_equal(raw, copy)
    pd.testing.assert_frame_equal(scores[hf.SIG], base[hf.SIG])
    assert previous.FEATURES == old_features and len(old_features) == 7
    assert scores.score.between(0., 1.).all() and scores.score.nunique() > 1
    assert log[0]["training_rows"] == 87  # purge eight immature labels and one original null
    assert log[0]["training_observed"][hf.FEATURES[1]] == 0
    assert log[1]["training_observed"][hf.FEATURES[1]] == 32
    for item in log:
        assert item["actual_features"] == ["fb_open_count", "ext_464a1a594ff43de4"]
        assert item["label"] == "label_exit_rule_net" and item["maturity_column"] == "actual_exit_date"
        assert item["rank_n_bins"] == 10 and item["parameters"]["max_depth"] == 2
        assert item["seeds"] == [17, 42, 73, 101, 202] and len(item["model_hashes"]) == 5
        assert item["seed_rank_invariance"] and item["status"] == "TRAINED"
        assert pd.Timestamp(item["max_label_maturity"]) < pd.Timestamp(item["year"], 1, 1)


def test_hf_unseen_perturbation_and_empty_input(sample):
    raw, fit, forecast, base = sample
    first, original = hf.train(raw, 1)
    fit[list(hf.HEAD.features)] *= 3
    base.score = -1.
    forecast[hf.TARGET] = 123.
    shifted = raw.copy()
    shifted.loc[shifted.index.get_level_values(0).year == 2019] *= -1.
    result, refit = hf.train(shifted, 2)
    before = result.signal_date.dt.year == 2018
    pd.testing.assert_frame_equal(first.loc[before], result.loc[before], check_exact=True)
    assert original[0] == refit[0]
    assert not first.loc[~before, "score"].equals(result.loc[~before, "score"])
    blank, log = hf.train(raw * np.nan, 1)
    assert blank.score.isna().all() and all(r["status"] == "ALLNAN" for r in log)
    pd.testing.assert_frame_equal(blank[hf.SIG], base[hf.SIG])


def test_no_extra_columns_missing_mask_keys_or_early_external_data(sample):
    raw, *_ = sample
    for wrong in (raw.iloc[:, ::-1], raw.assign(extra=1.)):
        with pytest.raises(ValueError, match="two registered"):
            hf.train(wrong, 1)
    with pytest.raises(ValueError, match="eligible key"):
        hf.train(raw.iloc[:-1], 1)
    raw.iloc[0, 1] = 1.
    with pytest.raises(ValueError, match="release window"):
        hf.train(raw, 1)
