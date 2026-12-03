"""Exact pre-event formulas and round-trip coefficient scaling for rolling OLS."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .contract import FEATURES

NAMES = list(FEATURES.values())
CONTROLS = ["lmsw_b", "apl_b", "lag20_vol", "lag20_turn", "lag_log_float_cap", "lag10_return", "lag10_max_return"]


def ols(y, x, z, minimum):
    finite = np.isfinite(y) & np.isfinite(x) & np.isfinite(z)
    if finite.sum() < minimum:
        return np.nan, np.nan, "INSUFFICIENT_VALID"
    X = np.column_stack((x[finite], z[finite]))
    scales = X.std(axis=0)
    if (scales <= 0).any():
        return np.nan, np.nan, "RANK_DEFICIENT"
    X = (X - X.mean(axis=0)) / scales
    design = np.column_stack((np.ones(len(X)), X))
    beta, _, rank, sing = np.linalg.lstsq(design, y[finite], rcond=None)
    if rank != 3:
        return np.nan, np.nan, "RANK_DEFICIENT"
    if sing[0] / sing[-1] > 1e8:
        return np.nan, np.nan, "CONDITION_NUMBER"
    b, c = beta[1:] / scales
    return float(b), float(c), "OK"


def salience(r, m):
    if len(r) != 10 or not (np.isfinite(r) & np.isfinite(m)).all():
        return np.nan
    score = np.abs(r - m) / (np.abs(r) + np.abs(m) + .1)
    w = np.power(.7, rankdata(-score, method="average"))
    return float(np.dot(w / w.sum(), r) - r.mean())


def pre_event(r, turnover, normal_turnover, m, attention, float_cap, event_positions):
    """The largest accessed index for an event at D is always D-1."""
    z = pd.Series(np.log(turnover + .00000255))
    v = z - z.shift(1).rolling(200, min_periods=160).mean()
    lag_r = np.r_[np.nan, r[:-1]]
    cross = lag_r * np.r_[np.nan, v.to_numpy()[:-1]]
    out = []
    for end in event_positions:
        lmsw = slice(max(0, end - 252), end)
        apl = slice(max(0, end - 60), end)
        a10 = slice(max(0, end - 10), end)
        a20 = slice(max(0, end - 20), end)
        if end >= 252:
            b1, c1, s1 = ols(r[lmsw], lag_r[lmsw], cross[lmsw], 200)
        else:
            b1, c1, s1 = np.nan, np.nan, "SHORT_WINDOW"
        if end >= 60:
            b2, c2, s2 = ols(r[apl], m[apl], attention[apl], 50)
        else:
            b2, c2, s2 = np.nan, np.nan, "SHORT_WINDOW"
        g3 = salience(r[a10], m[a10])
        valid_q = normal_turnover[a20]
        valid_q = valid_q[np.isfinite(valid_q)]
        cv = valid_q.std(ddof=1) / valid_q.mean() if end >= 20 and len(valid_q) >= 15 and valid_q.mean() > 0 else np.nan
        small = r[a20][np.isfinite(r[a20])]
        qt = turnover[a20][np.isfinite(turnover[a20])]
        complete10 = end >= 10 and np.isfinite(r[a10]).all()
        values = [c1, abs(c2), g3, cv, b1, b2,
                  small.std(ddof=1) if end >= 20 and len(small) >= 15 else np.nan,
                  qt.mean() if end >= 20 and len(qt) >= 15 else np.nan,
                  np.log(float_cap[end - 1]) if end > 0 and float_cap[end - 1] > 0 else np.nan,
                  float(np.prod(1 + r[a10]) - 1) if complete10 else np.nan,
                  float(np.max(r[a10])) if complete10 else np.nan]
        out.append(dict(zip(NAMES + CONTROLS, values, strict=True),
                        G1_status=s1, G2_status=s2, G3_status="OK" if np.isfinite(g3) else "INCOMPLETE_TEN",
                        G4_status="OK" if np.isfinite(cv) else "INSUFFICIENT_VALID_TURNOVER"))
    return out
