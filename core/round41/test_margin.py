"""All matrices here are synthetic. No candidate panel or private scores are read."""

import json

import numpy as np
import pandas as pd
import pytest

from core.round41 import margin


def _case(n=45):
    dates = pd.DatetimeIndex(
        [d for year in range(2018, 2024) for d in pd.bdate_range(f"{year}-02-01", periods=n)]
    )
    idx = pd.MultiIndex.from_product(
        [dates, [f"s{i:02d}" for i in range(20)]], names=margin.KEY
    )
    x = pd.DataFrame({"signal": np.tile(np.linspace(-1, 1, 20), len(dates))}, index=idx)
    x["noise"] = np.random.default_rng(41017).normal(size=len(idx))
    alpha = idx.to_frame(index=False)
    alpha["score"] = np.tile(np.linspace(0.70912, 0.60123, 20), len(dates))
    labels = pd.DataFrame(
        {
            margin.EXIT: idx.get_level_values(0) + pd.Timedelta(days=1),
            margin.NET: 0.05 * x.signal,
        },
        index=idx,
    )
    return alpha, x, labels


def test_grades_are_daily_percentiles_tied_and_bounded():
    _, _, labels = _case(1)
    labels.iloc[0, 1] = labels.iloc[1, 1]
    y = margin._grades(labels[margin.NET])
    assert y.iloc[0] == y.iloc[1] == 0
    assert y.min() == 0 and y.max() == 9
    assert y.iloc[-20:].tolist() == np.repeat(np.arange(10), 2).tolist()


def test_fixed_pairwise_score_margin_in_both_matrices(monkeypatch):
    alpha, x, labels = _case()
    original = margin.xgb.train
    calls = []

    def wrapped(params, matrix, num_boost_round):
        assert params == {
            "objective": "rank:pairwise",
            "eta": 0.02,
            "max_depth": 1,
            "reg_lambda": 30,
            "min_child_weight": 100,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "nthread": 1,
            "seed": 41017,
        }
        assert num_boost_round == 20
        groups = np.diff(matrix.get_uint_info("group_ptr"))
        assert (groups == 20).all()
        assert len(groups) == 45 * (2 + len(calls))
        assert np.array_equal(
            matrix.get_base_margin(), alpha.score.iloc[: matrix.num_row()].to_numpy(np.float32)
        )
        calls.append(len(groups))
        trained = original(params, matrix, num_boost_round=num_boost_round)
        predict = trained.predict

        def predict_checked(test, output_margin):
            assert output_margin
            assert np.array_equal(
                test.get_base_margin(), alpha.score.iloc[: test.num_row()].to_numpy(np.float32)
            )
            return predict(test, output_margin=True)

        trained.predict = predict_checked
        return trained

    monkeypatch.setattr(margin.xgb, "train", wrapped)
    current, audit = margin.residual(alpha, x, labels)
    assert calls == [90, 135, 180, 225]
    assert all(r["changed_rows"] > 0 for r in audit[2:])
    assert audit[0]["status"] == audit[1]["status"] == "warmup"
    assert current.score.iloc[-1] > alpha.score.iloc[-1]
    assert current.score.iloc[-20] < alpha.score.iloc[-20]
    pd.testing.assert_frame_equal(current.iloc[:1800], alpha.iloc[:1800])
    json.dumps(audit, allow_nan=False)


def test_future_outcomes_exits_and_features_cannot_change_prefix():
    alpha, x, labels = _case()
    day = x.index.get_level_values(0)
    late = (day.year == 2019) & (day.month == 2) & (day.day == 1)
    labels.loc[late, margin.EXIT] = pd.Timestamp("2020-01-01")
    out, audit = margin.residual(alpha, x, labels)
    assert audit[2]["train_rows"] == 1780
    assert audit[2]["max_train_exit"] < "2020-01-01"
    labels.loc[late | (day.year >= 2020), margin.NET] *= -100
    x.loc[day.year >= 2021, :] = 9999
    alpha.loc[day.year >= 2021, "score"] *= 10
    changed, other = margin.residual(alpha, x, labels)
    pd.testing.assert_frame_equal(out.loc[day.year <= 2020], changed.loc[day.year <= 2020])
    assert other[:3] == audit[:3]
    assert other[3]["model_sha256"] != audit[3]["model_sha256"]


def test_explicit_empty_rows_days_and_no_training_support():
    alpha, x, labels = _case()
    day = x.index.get_level_values(0)
    latest = day.unique()[-3:]
    x.loc[day == latest[0], :] = np.nan
    x.loc[day == latest[1], :] = 4.0
    x.iloc[-1, :] = np.nan
    # Availability in the prediction year alone cannot enable a column.
    x["new"] = np.where(day.year == 2023, np.arange(len(day)), np.nan)
    out, audit = margin.residual(alpha, x, labels)
    assert audit[-1]["features"] == ["signal", "noise"]
    assert audit[-1]["empty_feature_rows"] == 21
    assert audit[-1]["uninformative_days"] == 2
    assert audit[-1]["fallback_rows"] == 41
    pd.testing.assert_frame_equal(out.iloc[-60:-20], alpha.iloc[-60:-20])
    assert out.score.iloc[-1] == alpha.score.iloc[-1]
    for blank in (x * np.nan, x.iloc[:, :0], x.drop(x.index)):
        frozen, report = margin.residual(alpha, blank, labels)
        pd.testing.assert_frame_equal(frozen, alpha)
        assert sum(r["prediction_rows"] for r in report) == 0
    no_labels = labels.copy()
    no_labels[margin.EXIT] = pd.NaT
    frozen, report = margin.residual(alpha, x, no_labels)
    pd.testing.assert_frame_equal(frozen, alpha)
    assert all(r["train_rows"] == 0 for r in report)


def test_preserves_input_order_and_rejects_leakage_or_ambiguous_keys():
    alpha, x, labels = _case()
    model, rows = margin.residual(alpha, x, labels)
    rev = alpha.sample(frac=1, random_state=7)
    other, repeat = margin.residual(rev, x.iloc[::-1], labels.sample(frac=1, random_state=9))
    assert other.index.equals(rev.index)
    pd.testing.assert_frame_equal(other.sort_index(), model)
    assert repeat == rows
    with pytest.raises(ValueError, match="Forbidden"):
        margin.residual(alpha, x.join(labels), labels)
    with pytest.raises(ValueError, match="unique"):
        margin.residual(alpha, pd.concat([x, x]), labels)
    with pytest.raises(ValueError, match="Invalid score"):
        margin.residual(alpha.assign(signal_date=margin.END + pd.Timedelta(days=1)), x, labels)
