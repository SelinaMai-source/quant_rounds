"""Single fixed pairwise residual comparison on expanding development years."""

from __future__ import annotations

from hashlib import sha256

import numpy as np
import pandas as pd
import xgboost as xgb

DAY = "signal_date"
KEY = [DAY, "instrument_id"]
SCORE = "score"
EXIT = "actual_exit_date"
NET = "label_exit_rule_net"
START, END = pd.Timestamp("2018-01-02"), pd.Timestamp("2023-12-29")
PARAMS = {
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
ROUNDS = 20


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _inputs(alpha, features, labels):
    _require(
        list(alpha.columns) == KEY + [SCORE]
        and not alpha[KEY].isna().any().any()
        and alpha[DAY].between(START, END).all()
        and np.isfinite(alpha[SCORE]).all(),
        "Invalid score columns, key, date or nonfinite base",
    )
    base = alpha.set_index(KEY, verify_integrity=True)[SCORE].sort_index()
    for source in (features, labels):
        _require(
            isinstance(source.index, pd.MultiIndex)
            and list(source.index.names) == KEY
            and source.index.is_unique
            and source.columns.is_unique,
            "Expected unique date and instrument keys",
        )
    _require(set(labels.columns) == {EXIT, NET}, "Expected maturity and net label only")
    _require(
        not set(features.columns).intersection([*KEY, SCORE, EXIT, NET]),
        "Forbidden column in raw features",
    )
    x = features.reindex(base.index).astype(float)
    x = x.where(np.isfinite(x))
    target = labels.reindex(base.index)
    target[EXIT] = pd.to_datetime(target[EXIT])
    return base, x, target


def _observable(x):
    """Explicit row fallback and same-day observable cross-section test."""
    present = x.notna().any(axis=1)
    varied = x.groupby(level=DAY).transform("nunique").gt(1).any(axis=1)
    return present, varied


def _grades(y):
    # Right-closed percentile bins, equal grades for tied returns.
    ranks = y.groupby(level=DAY).rank(method="average", pct=True)
    return (np.ceil(10 * ranks) - 1).clip(0, 9).astype(np.int32)


def _train(base, x, target, cutoff, audit):
    day = base.index.get_level_values(DAY)
    mature = (day < cutoff) & target[EXIT].gt(day) & target[EXIT].lt(cutoff)
    mature &= target[NET].notna() & np.isfinite(target[NET])
    hist = x.loc[mature]
    audit["mature_rows"] = len(hist)
    columns = hist.columns[hist.nunique().gt(1)].tolist()
    if not columns or hist.empty:
        return None, []
    present, varied = _observable(hist[columns])
    idx = hist.index[present & varied]
    if idx.empty:
        return None, []
    y = _grades(target.loc[idx, NET])
    y = y.loc[y.groupby(level=DAY).transform("nunique").gt(1)]
    if y.empty:
        return None, []
    idx = y.index
    groups = y.groupby(level=DAY, sort=False).size().to_numpy()
    _require(
        idx.is_monotonic_increasing and groups.min() >= 2 and groups.sum() == len(idx),
        "Invalid ranking groups",
    )
    matrix = xgb.DMatrix(
        x.loc[idx, columns].to_numpy(),
        label=y.to_numpy(),
        group=groups,
        base_margin=base.loc[idx].to_numpy(),
        nthread=1,
    )
    model = xgb.train(dict(PARAMS), matrix, num_boost_round=ROUNDS)
    audit.update(
        {
            "train_rows": len(idx),
            "train_groups": len(groups),
            "max_train_signal": str(idx.get_level_values(DAY).max().date()),
            "max_train_exit": str(target.loc[idx, EXIT].max().date()),
            "features": list(map(str, columns)),
            "model_sha256": sha256(model.save_raw()).hexdigest(),
        }
    )
    return model, columns


def residual(
    alpha: pd.DataFrame, features: pd.DataFrame, labels: pd.DataFrame
) -> tuple[pd.DataFrame, list[dict]]:
    """Return frozen scores plus model residuals and aggregate per-year audit.

    Features are raw. The caller supplies development-only, maturity-masked labels.
    The original score is the margin in both matrices. Rows without information
    never enter the prediction matrix and retain their original precision.
    """
    base, x, target = _inputs(alpha, features, labels)
    out = base.astype(float).copy()
    years = base.index.get_level_values(DAY).year
    audits = []
    for year in range(2018, 2024):
        sample = base.loc[years == year]
        cutoff = pd.Timestamp(year, 1, 1)
        audit = {
            "code": "MARGIN",
            "year": year,
            "rows": len(sample),
            "status": "warmup" if year < 2020 else "no_samples",
            "fit_before_exclusive": str(cutoff.date()) if year >= 2020 else None,
            "mature_rows": 0,
            "train_rows": 0,
            "train_groups": 0,
            "features": [],
            "max_train_signal": None,
            "max_train_exit": None,
            "model_sha256": None,
            "empty_feature_rows": 0,
            "uninformative_days": 0,
            "prediction_rows": 0,
            "fallback_rows": len(sample),
            "changed_rows": 0,
        }
        audits.append(audit)
        if year < 2020 or sample.empty:
            continue
        model, columns = _train(base, x, target, cutoff, audit)
        if model is None:
            audit["status"] = "no_trainable_groups"
            continue
        test = x.loc[sample.index, columns]
        present, varied = _observable(test)
        idx = test.index[present & varied]
        audit.update(
            {
                "status": "predicted" if len(idx) else "no_observable_contrast",
                "empty_feature_rows": int((~present).sum()),
                "uninformative_days": int(test.index[~varied].get_level_values(DAY).nunique()),
                "prediction_rows": len(idx),
                "fallback_rows": len(sample) - len(idx),
            }
        )
        if idx.empty:
            continue
        margin = sample.loc[idx].to_numpy(dtype=float)
        matrix = xgb.DMatrix(test.loc[idx].to_numpy(), base_margin=margin, nthread=1)
        fitted = model.predict(matrix, output_margin=True)
        # XGBoost stores margins in float32. Add only its learned difference
        # to the original precision rather than rounding the anchor score.
        delta = fitted.astype(float) - matrix.get_base_margin().astype(float)
        _require(np.isfinite(delta).all(), "Nonfinite ranking increment")
        out.loc[idx] = margin + delta
        audit["changed_rows"] = int(np.count_nonzero(delta))
    result = alpha.copy()
    result[SCORE] = out.reindex(pd.MultiIndex.from_frame(alpha[KEY])).to_numpy()
    return result, audits
