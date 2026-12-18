"""Causal turnover windows, cross-sectional projection and invariant score slots."""

import numpy as np

DAY = "signal_date"
NAME = "instrument_id"
CODES = ("HHI20", "TSC20", "RESID20")


def concentration(active):
    """Input has one row per active stock session. Missing active turnover breaks a window."""
    if active.duplicated([NAME, "trade_date"]).any():
        raise ValueError("Duplicate price key")
    f = active.sort_values([NAME, "trade_date"]).reset_index(drop=True)
    v = f.turnover_rate.astype(float)
    f["valid"] = v.where(np.isfinite(v) & v.ge(0))
    f["sq"] = f.valid**2
    stats = (
        f.groupby(NAME, sort=False)[["valid", "sq"]]
        .rolling(20, min_periods=20)
        .agg({"valid": ["sum", "max"], "sq": ["sum"]})
        .reset_index(level=0, drop=True)
    )
    total = stats["valid", "sum"].where(stats["valid", "sum"].gt(0))
    values = f[[NAME, "trade_date"]].rename(columns={"trade_date": DAY})
    values["TSC20"] = -20 * stats["valid", "max"] / total
    values["HHI20"] = -stats["sq", "sum"] / total.pow(2)
    return values


def residuals(frame):
    """Residualize percentile ranks only where both inputs vary in the observed field."""
    z = frame.dropna(subset=["TSC20", "HHI20"])
    ranks = z.groupby(DAY)[["TSC20", "HHI20"]].rank(pct=True)
    centered = ranks - ranks.groupby(z[DAY]).transform("mean")
    x, y = centered.HHI20, centered.TSC20
    denominator = x.pow(2).groupby(z[DAY]).transform("sum")
    beta = (x * y).groupby(z[DAY]).transform("sum") / denominator.where(denominator.gt(1e-14))
    residual = y - beta * x
    good = x.groupby(z[DAY]).transform("size").ge(3) & residual.groupby(z[DAY]).transform(
        "std"
    ).gt(1e-10)
    return residual.where(good).reindex(frame.index)


def order(frame):
    return frame.sort_values([DAY, "score", NAME], ascending=[True, False, True], kind="stable")


def rerank(slots, name):
    """Reassign unchanged score values to finite names. Preserve all original budgets."""
    if slots.duplicated([DAY, NAME]).any() or not np.isfinite(slots.score).all():
        raise ValueError("Non-unique or invalid baseline")
    original = order(slots).reset_index(drop=True)
    mapped = original.copy()
    field = original[name].where(np.isfinite(original[name]))
    good = field.notna()
    mixed = 0.9 * original.groupby(DAY).score.rank(pct=True) + 0.1 * field.groupby(
        original[DAY]
    ).rank(pct=True)
    target = (
        original.loc[good]
        .assign(mixed=mixed)
        .sort_values([DAY, "mixed", "score", NAME], ascending=[True, False, False, True])
        .index
    )
    if (
        not original.loc[target, DAY]
        .reset_index(drop=True)
        .equals(original.loc[good, DAY].reset_index(drop=True))
    ):
        raise ValueError("Crossed session boundary")
    mapped.loc[target, "score"] = original.loc[good, "score"].to_numpy()
    ranked = order(mapped).reset_index(drop=True)
    # An existing tie may otherwise move a missing name without changing its score.
    bad = original.loc[(~good) & original[NAME].ne(ranked[NAME]), DAY].unique()
    restore = original[DAY].isin(bad)
    ranked.loc[restore, :] = original.loc[restore, :]
    if not original[[DAY, "score"]].equals(ranked[[DAY, "score"]]):
        raise ValueError("Score distribution changed")
    if not original.loc[~good, NAME].equals(ranked.loc[~good, NAME]):
        raise ValueError("Missing signal changed position")
    ranked["allocation_multiplier"] = original.allocation_multiplier
    audit = original[[DAY, "allocation_multiplier"]].copy()
    audit["slot"] = original.groupby(DAY).cumcount() + 1
    audit["changed"] = original[NAME].ne(ranked[NAME])
    audit["tie_fallback"] = restore
    return ranked, audit


def correlation(x, y, day, *, rank=True):
    keep = x.notna() & y.notna()
    a, b = x[keep], y[keep]
    if rank:
        a, b = a.groupby(day).rank(), b.groupby(day).rank()
    a = a - a.groupby(day).transform("mean")
    b = b - b.groupby(day).transform("mean")
    xx = a.pow(2).groupby(day).sum()
    yy = b.pow(2).groupby(day).sum()
    xy = (a * b).groupby(day).sum()
    valid = xx.gt(1e-15) & yy.gt(1e-15) & a.groupby(day).size().ge(3)
    return (xy / np.sqrt(xx * yy)).loc[valid].dropna()


def attribution(x):
    neighbors = correlation(x.TSC20, x.HHI20, x[DAY])
    raw = correlation(x.RESID20, x.groupby(DAY).HHI20.rank(pct=True), x[DAY], rank=False)
    reranked = correlation(x.RESID20, x.HHI20, x[DAY])
    if raw.empty or raw.abs().max() > 1.0e-9:
        raise ValueError("Rank projection failed")
    return {
        "raw_neighbor_mean_daily_spearman": float(neighbors.mean()),
        "matched_days": len(neighbors),
        "projection_max_abs_pearson": float(raw.abs().max()),
        "residual_reranked_mean_spearman": float(reranked.mean()),
        "projected_days": len(raw),
    }
