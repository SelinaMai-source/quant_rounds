"""Matched, descriptive tail comparisons. Never build features from the outcome groups."""

from __future__ import annotations

from math import ceil

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from core.round7.contract import FIVE_FEATURES
from core.round40.contract import KEY, read, require, save

from .development import DAY, END, ID, OUT, PRIVATE, START, alpha_scores, panel


def augment():
    blocks = []
    for group in ["auction", "daily", "sector"]:
        f = (
            pd.read_parquet(PRIVATE / (group + ".parquet"))
            .set_index(KEY, verify_integrity=True)
            .sort_index()
        )
        require(
            f.index.get_level_values(0).max() <= END
            and f.index.get_level_values(0).min() >= START,
            "Non-development input",
        )
        require(not blocks or blocks[0].index.equals(f.index), "Factor key mismatch")
        blocks.append(f)
    return pd.concat(blocks, axis=1, verify_integrity=True).astype(float)


def tail_groups(f):
    h = (
        f.loc[f.trigger_half & f.ret.notna()]
        .sort_values(["ret", DAY, ID], kind="stable")
        .copy()
    )
    h["bucket"] = "middle"
    n = ceil(0.2 * len(h))
    h.iloc[:n, h.columns.get_loc("bucket")] = "bottom"
    h.iloc[-n:, h.columns.get_loc("bucket")] = "top"
    return h


def holm(values):
    s = values.dropna().sort_values()
    return (s * np.arange(len(s), 0, -1)).cummax().clip(upper=1).reindex(values.index)


def comparisons(h, new):
    primary = read(OUT / "forensic_protocol.json")["primary"]
    rows = []
    for name in primary + ["recent_high_turnover_net", "g0_turnover", "risk", *new]:
        x = h.loc[h.bucket.eq("top"), name].dropna()
        y = h.loc[h.bucket.eq("bottom"), name].dropna()
        if min(len(x), len(y)) < 5:
            continue
        u, p = mannwhitneyu(x, y, alternative="two-sided", method="asymptotic")
        diffs = []
        for _, z in h.groupby(h.signal_date.dt.year):
            med = z.groupby("bucket")[name].median()
            if pd.notna(med.get("top")) and pd.notna(med.get("bottom")):
                diffs.append(med["top"] - med["bottom"])
        rows.append(
            {
                "dimension": name,
                "family": "primary" if name in primary else "exploratory",
                "top_n": len(x),
                "bottom_n": len(y),
                "top_median": x.median(),
                "bottom_median": y.median(),
                "probability_top_higher": u / len(x) / len(y),
                "p_two_sided": p,
                "years_paired": len(diffs),
                "years_top_median_higher": sum(v > 0 for v in diffs),
                "years_top_median_lower": sum(v < 0 for v in diffs),
            }
        )
    results = pd.DataFrame(rows)
    results["holm_p"] = results.groupby("family").p_two_sided.transform(holm)
    return results


def correlations(extended, until=END):
    base = panel()[list(FIVE_FEATURES)]
    idx = alpha_scores().set_index(KEY).index
    frame = base.join(extended).reindex(idx)
    frame = frame.loc[frame.index.get_level_values(0) <= until]
    rows = []
    for name in extended:
        y = frame[name]
        if not y.notna().any():
            continue
        raw = frame[list(FIVE_FEATURES)].where(y.notna(), axis=0)
        x = raw.groupby(level=0).rank(pct=True)
        yy = (
            raw.notna()
            .astype(float)
            .where(raw.notna())
            .mul(y, axis=0)
            .groupby(level=0)
            .rank(pct=True)
        )
        xx = x - x.groupby(level=0).transform("mean")
        dy = yy - yy.groupby(level=0).transform("mean")
        cov = (xx * dy).groupby(level=0).sum()
        var = (xx**2).groupby(level=0).sum() * (dy**2).groupby(level=0).sum()
        rho = (cov / np.sqrt(var.where(var > 1e-18))).where(x.groupby(level=0).count().ge(5))
        for feat in FIVE_FEATURES:
            rows.append(
                {
                    "feature": name,
                    "baseline": feat,
                    "eligible_days": int(rho[feat].count()),
                    "mean_rank_corr": rho[feat].mean(),
                    "mean_abs_rank_corr": rho[feat].abs().mean(),
                }
            )
    return pd.DataFrame(rows)


def main():
    f = pd.read_parquet(PRIVATE / "second.parquet")
    new = augment()
    sample = f.join(new, on=KEY, validate="one_to_one")
    h = tail_groups(sample)
    require(len(h) == 187 and h.actual_exit_date.max() <= END, "Mature sample")
    hit = h.ret
    stats = {
        "n": len(h),
        "top_cutoff": hit[h.bucket.eq("top")].min(),
        "bottom_cutoff": hit[h.bucket.eq("bottom")].max(),
        "over_20pct": int(hit.gt(0.20).sum()),
        "over_50pct": int(hit.gt(0.50).sum()),
        "under_minus5pct": int(hit.lt(-0.05).sum()),
        "mean_excluding_above20": hit[hit.le(0.2)].mean(),
        "fraction_of_gross_winners_over20": hit[hit.gt(0.2)].sum() / hit[hit.gt(0)].sum(),
        "overall_mean": hit.mean(),
        "max_ret": hit.max(),
        "min_ret": hit.min(),
        "median": hit.median(),
        "available_features": new.columns[new.notna().any()].tolist(),
        "unavailable_features": new.columns[new.isna().all()].tolist(),
    }
    save(OUT / "tail_audit.json", stats)
    yearly = h.groupby(h.signal_date.dt.year).ret.agg(["count", "mean", "median", "max", "min"])
    yearly.to_csv(OUT / "hits_by_year.csv")
    h.groupby("bucket").ret.agg(["count", "mean", "median", "max", "min"]).to_csv(
        OUT / "tail_buckets.csv"
    )
    test = comparisons(h, stats["available_features"])
    test.to_csv(OUT / "tail_comparison.csv", index=False)
    rho = correlations(new)
    rho.to_csv(OUT / "correlations.csv", index=False)
    correlations(new, pd.Timestamp("2019-12-31")).to_csv(OUT / "warmup_corr.csv", index=False)
    rows = []
    for name in new:
        z = rho.loc[rho.feature.eq(name)].dropna()
        strongest = z.loc[z.mean_rank_corr.abs().idxmax()] if not z.empty else None
        rows.append(
            {
                "feature": name,
                "available": new[name].notna().sum(),
                "keys": len(new),
                "coverage": new[name].notna().mean(),
                "hit_n": h[name].notna().sum(),
                "strongest_baseline": strongest.baseline if strongest is not None else None,
                "max_abs_mean_rank_corr": abs(strongest.mean_rank_corr)
                if strongest is not None
                else None,
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "availability.csv", index=False)
    print(
        test[
            [
                "dimension",
                "top_median",
                "bottom_median",
                "probability_top_higher",
                "p_two_sided",
                "holm_p",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(
        pd.DataFrame(rows)[
            ["feature", "available", "strongest_baseline", "max_abs_mean_rank_corr"]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
