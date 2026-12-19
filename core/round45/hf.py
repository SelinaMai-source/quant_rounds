"""Independent seven-column ranking head, using the locked Ten masks and label.

The annual fit consumes dated signal columns and matured returns only. Ten
features determine the historical eligibility masks in the original loader.
Neither predictions nor feature values from either original head enter a tree.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import numpy as np
import pandas as pd
import xgboost as xgb

from core.round44 import native

FEATURES = [
    "fb_open_count",
    "fb_after_seal_amt_ratio",
    "fb_close_to_vwap",
    "ind_seal_time_rank",
    "ind_has_high_board",
    "ext_464a1a594ff43de4",
    "ext_cd14d55cc4b2e087",
]
HEAD = native.HEADS["ten"]
TARGET = HEAD.target
MATURITY = HEAD.label_end_column
KEYS, SIG = native.KEYS, native.SIG
SEEDS = native.SEEDS


def _validate(raw):
    native.require(
        isinstance(raw, pd.DataFrame) and list(raw.columns) == FEATURES,
        "Expected the seven registered HF columns in order",
    )
    native.require(
        all(pd.api.types.is_float_dtype(dtype) for dtype in raw.dtypes),
        "Expected floating-point HF inputs",
    )
    values = native._validated_panel(raw)
    before = values.index.get_level_values("trade_date") < native.START
    native.require(
        not values.loc[before, FEATURES[-2:]].notna().any().any(),
        "External observations precede their release window",
    )
    return values


def _job(year, fit, forecast, values):
    start = pd.Timestamp(year, 1, 1)
    native.require(
        len(fit) > 0
        and len(forecast) > 0
        and set(fit.trade_date.dt.year) == set(range(year - 3, year))
        and fit[MATURITY].lt(start).all()
        and fit[MATURITY].gt(fit.trade_date).all()
        and np.isfinite(fit[TARGET].to_numpy(dtype=float)).all()
        and fit.groupby("trade_date").size().min() >= 2,
        "Training requires three complete calendar folds and matured Ten labels",
    )
    native.require(
        forecast.trade_date.dt.year.eq(year).all() and forecast.trade_date.lt(native.CUT).all(),
        "Wrong forecast year or cutoff",
    )

    def attach(table, columns):
        keys = pd.MultiIndex.from_frame(table[KEYS])
        native.require(
            keys.is_unique and keys.is_monotonic_increasing,
            "Ranker inputs must use unique, ordered Ten keys",
        )
        native.require(keys.isin(values.index).all(), "HF input missing an eligible key")
        return (
            table[columns].join(values, on=KEYS, validate="one_to_one").reset_index(drop=True)
        )

    # Strip every other field before handing work to the estimator.
    return year, attach(fit, [*KEYS, TARGET, MATURITY]), attach(forecast, KEYS)


def _params(seed):
    settings = native.models.params(HEAD, seed)
    bins = settings.pop("rank_n_bins")
    native.require(
        bins == 10
        and settings["max_depth"] == 2
        and settings["n_estimators"] == 100
        and settings["objective"] == "rank:ndcg"
        and settings["eval_metric"] == "ndcg@2"
        and settings["subsample"] == settings["colsample_bytree"] == 1.0
        and settings["random_state"] == seed,
        "Native Ten ranking parameters changed",
    )
    return settings


def _annual(job):
    year, fit, forecast = job
    prediction = forecast[KEYS].rename(columns={"trade_date": "signal_date"})
    a = fit[FEATURES].to_numpy(dtype=np.float32)
    b = forecast[FEATURES].to_numpy(dtype=np.float32)
    native.require(
        not np.isinf(a).any() and not np.isinf(b).any(), "HF values overflow float32"
    )
    evidence = {
        "head": "HF_HEAD",
        "year": int(year),
        "train_start": int(year) - 3,
        "train_end": int(year) - 1,
        "label": TARGET,
        "maturity_column": MATURITY,
        "max_label_maturity": str(fit[MATURITY].max().date()),
        "training_rows": len(fit),
        "prediction_rows": len(forecast),
        "training_days": int(fit.trade_date.nunique()),
        "prediction_days": int(forecast.trade_date.nunique()),
        "actual_features": list(FEATURES),
        "training_observed": {c: int(fit[c].count()) for c in FEATURES},
        "forecast_observed": {c: int(forecast[c].count()) for c in FEATURES},
        "fit_mask_sha256": native.frame_digest(fit[KEYS]),
        "forecast_mask_sha256": native.frame_digest(forecast[KEYS]),
        "training_values_sha256": native.frame_digest(fit),
        "forecast_values_sha256": native.frame_digest(forecast),
        "rank_n_bins": HEAD.rank_n_bins,
        "xgboost_version": xgb.__version__,
        "seeds": [],
        "model_hashes": [],
        "seed_forecast_hashes": [],
        "parameters": {k: v for k, v in _params(SEEDS[0]).items() if k != "random_state"},
    }
    if not np.isfinite(a).any() or not np.isfinite(b).any():
        # Constant predictions in the missing-input control would create a
        # spurious ranking. Preserve the full native key set with no signal.
        result = prediction.assign(score=np.nan)
        evidence.update(status="ALLNAN", seed_rank_invariance=None)
    else:
        relevance = native.models.native.daily_relevance(
            fit, target=TARGET, n_bins=HEAD.rank_n_bins
        ).to_numpy(dtype=np.int32)
        qid = fit.trade_date.factorize(sort=True)[0]
        predictions = []
        for seed in SEEDS:
            ranker = xgb.XGBRanker(**_params(seed))
            ranker.fit(a, relevance, qid=qid, verbose=False)
            score = ranker.predict(b)
            booster = ranker.get_booster()
            native.require(
                booster.num_boosted_rounds() == 100
                and ranker.n_features_in_ == len(FEATURES)
                and np.isfinite(score).all(),
                "Invalid HF estimator or nonfinite forecast",
            )
            frame = prediction.assign(score=score)
            predictions.append(frame)
            evidence["seeds"].append(int(seed))
            evidence["seed_forecast_hashes"].append(native.frame_digest(frame))
            evidence["model_hashes"].append(
                sha256(booster.save_raw(raw_format="json")).hexdigest()
            )
        native.train.assert_seed_rank_invariance(predictions)
        result = native.train.ensemble_rank_pct(predictions)
        evidence.update(status="TRAINED", seed_rank_invariance=True)
    evidence["prediction_values_sha256"] = native.frame_digest(result.sort_values(SIG))
    return result, evidence


def train(raw, workers):
    """Fit each annual fold from scratch and return predictions in original Ten key order."""
    native.require(type(workers) is int and workers > 0, "workers must be a positive integer")
    native.require(
        TARGET == "label_exit_rule_net"
        and MATURITY == "actual_exit_date"
        and tuple(SEEDS) == (17, 42, 73, 101, 202),
        "Unexpected native Ten training contract",
    )
    values = _validate(raw)
    panels = native._head_panel(HEAD)
    jobs = [_job(year, fit, fc, values) for year, fit, fc in native._folds(HEAD, panels)]
    native.require(bool(jobs), "Missing annual folds")
    if workers == 1 or not any(values.count()):
        results = list(map(_annual, jobs))
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            results = list(pool.map(_annual, jobs))
    scores = pd.concat([part for part, _ in results], ignore_index=True)
    base = panels[2][SIG].reset_index(drop=True)
    native._same(scores[SIG].sort_values(SIG), base.sort_values(SIG))
    ordered = base.merge(scores, on=SIG, how="left", sort=False, validate="one_to_one")
    native._same(ordered[SIG], base)
    return ordered[native.PRED], [audit for _, audit in results]
