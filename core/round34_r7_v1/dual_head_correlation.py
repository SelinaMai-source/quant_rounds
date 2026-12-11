"""Screen additions on each R7 candidate cross-section and compare conditional information."""
from itertools import combinations

import numpy as np
import pandas as pd

from core.round30_r7_v1.baseline import KEYS
from core.round34_r7_v1 import core_factors

MIN_NAMES = 8
MIN_DATES = 120
COMBINATION_LIMIT = .65
REPLACEMENT_LIMIT = .75
SENSITIVITY_LIMIT = .60
MAX_GROUP_SIZE = 3
CONDITIONAL_MARGIN = .01


def factor_column(key):
    return "archive_" + key.removeprefix("factor_")


def candidate_sample(root, head, bounds, values):
    start, end = map(pd.Timestamp, bounds)
    fields = [*KEYS, *head.features, head.target, head.label_end_column]
    panel = pd.read_parquet(root / f"data/{head.name}_candidates.parquet", columns=fields,
                            filters=[("trade_date", ">=", start), ("trade_date", "<=", end)])
    return panel.dropna(subset=list(head.features)).join(values, on=KEYS, validate="one_to_one")


def pair_statistics(frame, left, right):
    aligned = frame[["trade_date", left, right]].dropna()
    grouped = aligned.groupby("trade_date", sort=True)
    ranks = grouped[[left, right]].rank()
    centered = ranks - ranks.groupby(aligned.trade_date).transform("mean")
    x, y = centered[left], centered[right]
    den = x.pow(2).groupby(aligned.trade_date).sum() * y.pow(2).groupby(aligned.trade_date).sum()
    daily = x.mul(y).groupby(aligned.trade_date).sum().div(den.where(den.gt(0)).pow(.5))
    daily = daily.loc[grouped.size().ge(MIN_NAMES)].dropna()
    annual = daily.groupby(daily.index.year).agg(["size", "mean"])
    means = annual.loc[annual["size"].ge(25), "mean"]
    return {
        "left": left, "right": right, "days": len(daily),
        "mean_daily_rank_rho": core_factors._number(daily.mean()),
        "median_abs_annual_rho": core_factors._number(means.abs().median()),
        "annual_rho": {str(y): float(r) for y, r in means.items()},
    }


def screen_groups(samples, prior_fields, available):
    field_to_factor = {factor_column(key): key for key in available}
    keys = sorted(field_to_factor)
    rows = {}
    for head, frame in samples.items():
        fields = [*prior_fields[head], *keys]
        rows[head] = {tuple(sorted((a, b))): pair_statistics(frame, a, b) for a, b in combinations(fields, 2)}
    pairs, decisions = set(), []
    for a, b in combinations(keys, 2):
        checks = {head: matrix[(a, b)] for head, matrix in rows.items()}
        comparable = all(row["days"] >= MIN_DATES and row["median_abs_annual_rho"] is not None
                         for row in checks.values())
        compatible = comparable and all(row["median_abs_annual_rho"] < COMBINATION_LIMIT
                                        and abs(row["mean_daily_rank_rho"]) < COMBINATION_LIMIT
                                        for row in checks.values())
        if compatible:
            pairs.add((a, b))
        decisions.append({"factors": [field_to_factor[a], field_to_factor[b]], "compatible": compatible,
                          "reason": "COMPATIBLE" if compatible else "REDUNDANT" if comparable else "NA_SUPPORT",
                          "head_statistics": checks})
    groups = [(key,) for key in keys]
    for size in range(2, MAX_GROUP_SIZE + 1):
        groups.extend(group for group in combinations(keys, size)
                      if all(edge in pairs for edge in combinations(group, 2)))
    return [tuple(field_to_factor[key] for key in group) for group in groups], {
        "head_feature_pairs": {head: list(stats.values()) for head, stats in rows.items()},
        "new_pair_decisions": decisions,
    }


def _rank_sample(frame, columns):
    values = frame[["trade_date", *columns]].dropna()
    groups = values.groupby("trade_date", sort=False)
    counts = groups.size()
    ranks = groups[columns].rank(pct=True)
    dates = values.trade_date
    eligible = dates.map(counts).ge(MIN_NAMES)
    centered = (ranks - ranks.groupby(dates).transform("mean")).loc[eligible]
    return centered, dates.loc[eligible]


def _conditional_ic(z, dates, field, target, others):
    if z.empty:
        return None
    design = z[others].to_numpy()
    pair = z[[field, target]].to_numpy()
    residual = pair - design @ np.linalg.lstsq(design, pair, rcond=1e-6)[0]
    x, y = (pd.Series(col, index=z.index) for col in residual.T)
    den = x.pow(2).groupby(dates).sum() * y.pow(2).groupby(dates).sum()
    rho = x.mul(y).groupby(dates).sum().div(den.where(den.gt(1e-16)).pow(.5)).dropna()
    yearly = rho.groupby(rho.index.year).agg(["size", "mean"])
    values = yearly.loc[yearly["size"].ge(25), "mean"]
    if len(rho) < 60 or len(values) < 2:
        return None
    direction = np.sign(rho.mean())
    return core_factors._number(max(0, (values * direction).median()))


def replacement_candidates(frame, head, new_fields, *, minimum=REPLACEMENT_LIMIT):
    """Use only this forecast fold's previously matured labels."""
    edges = {}
    strongest = None
    for old in head.features:
        if old == "d1_open_gap":
            continue
        for new in new_fields:
            stats = pair_statistics(frame, old, new)
            rho = stats["median_abs_annual_rho"]
            if stats["days"] >= 60 and rho is not None and (
                strongest is None or rho > strongest["median_abs_annual_rho"]
            ):
                strongest = stats
            if stats["days"] >= 60 and rho is not None and rho >= minimum:
                edges.setdefault(old, {})[new] = stats
    return edges, strongest


def adjusted_fields(frame, head, new_fields, edges):
    decisions = []
    drop = set()
    for old in head.features:
        competitors = sorted(edges.get(old, {}).keys() & set(new_fields))
        if not competitors:
            continue
        controls = [field for field in head.features if field not in drop and field != old]
        columns = [old, head.target, *controls, *new_fields]
        ranks, dates = _rank_sample(frame, columns)
        old_value = _conditional_ic(ranks, dates, old, head.target, [*controls, *new_fields])
        strengths = {new: _conditional_ic(ranks, dates, new, head.target,
                                          [old, *controls, *(x for x in new_fields if x != new)])
                     for new in competitors}
        passed = old_value is not None and old_value < .03 and any(
            value is not None and value >= old_value + CONDITIONAL_MARGIN for value in strengths.values())
        if passed:
            drop.add(old)
        decisions.append({"old_field": old, "old_conditional_rank_ic": old_value,
                          "new_conditional_rank_ic": strengths, "removed": passed,
                          "correlations": {new: edges[old][new] for new in competitors}})
    return [old for old in head.features if old not in drop], decisions
