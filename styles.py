"""Paired time-series growth, common stationary blocks and Holm adjustment."""

import numpy as np
from scipy.special import ndtr
import pandas as pd


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    adj[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adj


def hac_p(values, lag):
    n = len(values)
    if n < lag + 2:
        return np.nan
    centered = values - values.mean()
    gamma = centered @ centered / n
    for k in range(1, lag + 1):
        gamma += 2 * (1 - k / (lag + 1)) * (centered[k:] @ centered[:-k] / n)
    if gamma <= 0:
        return 1.0 if abs(values.mean()) < 1e-15 else np.nan
    return float(2 * ndtr(-abs(values.mean()) / np.sqrt(gamma / n)))


def indicators(frame):
    """Input rows must be chronologically ordered, one row per session."""
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Provide sorted, unique dates")
    out = pd.DataFrame(
        {
            "breadth5": frame.market_up_ratio.rolling(5).mean(),
            "size10": frame.size_spread.rolling(10).sum(),
            "dispersion5": frame.cross_vol.rolling(5).mean(),
            "trend10": frame.ew_return.rolling(10).sum(),
            "seal5": frame.market_seal_success_rate.rolling(5).mean(),
            "supply": np.log1p(frame.market_limit_count)
            - np.log1p(frame.market_limit_count.shift().rolling(20).mean()),
            "follow5": frame.prev_limit_relimit_rate.rolling(5).mean(),
        },
        index=frame.index,
    )
    for c in list(out):
        out[c + "_pct"] = out[c].rolling(126, min_periods=60).rank(pct=True)
    return out


def difference(d, s):
    high = s.ge(2 / 3) & d.notna()
    low = s.le(1 / 3) & d.notna()
    a, b = d[high], d[low]
    if min(len(a), len(b)) < 5:
        return len(a), len(b), np.nan, np.nan, np.nan, np.nan
    # The influence series retains chronological gaps between low and high states.
    weights = np.where(high, d.fillna(0) / high.mean(), 0.0) - np.where(
        low, d.fillna(0) / low.mean(), 0.0
    )
    return len(a), len(b), a.mean(), b.mean(), a.mean() - b.mean(), hac_p(weights, 20)
