"""Three-column partial ridge using only historically mature observations.

Only the original head's dated masks and linear bases are reused. Each call
projects the supplied columns from scratch, including permutation controls.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from core.round30_r7_v1.baseline import fit_panel
from core.round44.native import CUT, GAP_FLOOR, KEYS, SOURCE, START, _validated_panel, require
from core.round44.screen import center

FEATURES = ["fb_open_count", "ext_464a1a594ff43de4", "hhi_pre20"]
ALPHA = 100.0


@dataclass(frozen=True)
class Basis:
    fit_keys: pd.MultiIndex
    forecast_keys: pd.MultiIndex
    x: np.ndarray
    pinv: np.ndarray
    forecast_x: np.ndarray
    target_residual: np.ndarray


def _load(head, end):
    # Only original feature columns are permitted on forecast rows.
    prior = pd.Timestamp(end.year, 1, 1)
    cols = KEYS + list(head.features)
    training = pd.read_parquet(
        SOURCE / f"data/{head.name}_train.parquet",
        columns=cols+[head.target, head.label_end_column],
        filters=[("trade_date", ">=", pd.Timestamp(START.year-3, 1, 1)),
                 ("trade_date", "<", prior), (head.label_end_column, "<", prior)],
    )
    keys = pd.read_parquet(
        SOURCE / f"private/scopes/{head.name}_base.parquet",
        columns=["signal_date", "instrument_id"],
        filters=[("signal_date", ">=", START), ("signal_date", "<", end)],
    ).rename(columns={"signal_date": "trade_date"})
    candidates = pd.read_parquet(
        SOURCE / f"data/{head.name}_candidates.parquet", columns=cols,
        filters=[("trade_date", ">=", START), ("trade_date", "<", end)],
    )
    forecast = keys.merge(candidates, on=KEYS, validate="one_to_one")
    require(len(keys) == len(forecast) and not training.duplicated(KEYS).any(),
            "Original head key coverage changed")
    return training, forecast


def _basis(head, fit, forecast):
    def ranked(block):
        fields = block[list(head.features)]
        require(np.isfinite(fields.to_numpy(dtype=float)).all(), "Original mask is incomplete")
        return center(fields, block.trade_date).to_numpy(dtype=float)

    x, forecast_x = ranked(fit), ranked(forecast)
    y = center(fit[head.target], fit.trade_date).to_numpy(dtype=float)
    # Use a rank-revealing inverse. Constant and collinear controls are allowed.
    pinv = np.linalg.pinv(x, rcond=1e-10)
    residual = y - x @ (pinv @ y)
    for a in (x, pinv, forecast_x, residual):
        a.flags.writeable = False
    return Basis(pd.MultiIndex.from_frame(fit[KEYS]), pd.MultiIndex.from_frame(forecast[KEYS]),
                 x, pinv, forecast_x, residual)


def _designs(head, training, forecast, end):
    annual = []
    for year in range(START.year, end.year+1):
        fit = fit_panel(head, training, year)
        require(fit[head.label_end_column].lt(pd.Timestamp(year, 1, 1)).all()
                and fit[head.label_end_column].gt(fit.trade_date).all(),
                "Invalid maturity for ridge training")
        # Preserve the native >=2 rule before applying the per-head gap mask.
        fit = fit.loc[fit.d1_open_gap.ge(GAP_FLOOR)]
        test = forecast.loc[forecast.trade_date.dt.year.eq(year)
                            & forecast.trade_date.lt(end)
                            & forecast.d1_open_gap.ge(GAP_FLOOR)]
        if test.empty:
            continue
        require(not fit.empty and np.isfinite(fit[head.target].to_numpy(float)).all(),
                "No usable mature training labels")
        annual.append(_basis(head, fit, test))
    require(bool(annual), "No eligible forecast keys")
    return tuple(annual)


def _vintage(head):
    paths = [SOURCE / f"private/scopes/{head.name}_base.parquet",
             SOURCE / f"data/{head.name}_train.parquet",
             SOURCE / f"data/{head.name}_candidates.parquet"]
    return tuple((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns) for s in (p.stat() for p in paths))


@lru_cache(maxsize=4)
def _original(head, end, vintage):
    """Immutable per-head design. The cache never sees added columns or forecasts of them."""
    return _designs(head, *_load(head, end), end)


def _predict(basis, raw):
    def values(keys):
        block = raw.reindex(keys)
        ranked = center(block, keys.get_level_values(0)).to_numpy(dtype=float)
        return ranked, block.notna().to_numpy()

    z, _ = values(basis.fit_keys)
    g, observed = values(basis.forecast_keys)
    projection = basis.pinv @ z
    a = z - basis.x @ projection
    # Missing inputs have exactly zero contribution, including after projection.
    b = np.where(observed, g - basis.forecast_x @ projection, 0.)
    weight = np.linalg.solve(a.T @ a + ALPHA*np.eye(len(FEATURES)), a.T @ basis.target_residual)
    return pd.Series(b @ weight, index=basis.forecast_keys, name="delta")


def fold(head, raw, end):
    """Return one unscaled, time-ordered residual forecast on the original eligible keys."""
    end = pd.Timestamp(end)
    require(START < end <= CUT and end == end.normalize(), "Invalid valuation cutoff")
    require(isinstance(raw, pd.DataFrame) and list(raw) == FEATURES,
            "Expected the three registered ridge inputs in order")
    values = _validated_panel(raw)
    dates = values.index.get_level_values(0)
    require(values.loc[dates < START, FEATURES[1]].isna().all(),
            "External observations precede their release window")
    designs = _original(head, end, _vintage(head))
    result = pd.concat([_predict(basis, values) for basis in designs]).sort_index()
    require(result.index.is_unique and np.isfinite(result.to_numpy()).all(),
            "Invalid ridge forecast")
    return result
