"""Measure the existing R7 factors and freeze the inputs of the core predictor."""
from pathlib import Path

import numpy as np
import pandas as pd

from coalpha.fitness import moving_block_ci
from coalpha.state import freeze
from core.round27.io import write_json
from core.round30_r7_v1.baseline import KEYS, read
from core.round34_r7_v1.baseline import E0
from core.round7.contract import FIVE_HEAD, TEN_HEAD
from core.stock_readonly import sha256_file

HEADS = (FIVE_HEAD, TEN_HEAD)
RISK_FEATURES = ("auction_score", "style_score", "market_up_ratio", "market_limit_count",
                 "up_count_ma20", "breadth_pass", "allocation_multiplier")


def _daily(frame, field, outcome):
    aligned = frame[["trade_date", field, outcome]].dropna()
    dates = aligned.trade_date
    pair = aligned[[field, outcome]]
    groups = pair.groupby(dates)
    ranks = groups.rank()
    counts = groups.size()

    def daily_correlation(values):
        centered = values - values.groupby(dates).transform("mean")
        x, y = centered[field], centered[outcome]
        numerator = x.mul(y).groupby(dates).sum()
        scale = x.pow(2).groupby(dates).sum() * y.pow(2).groupby(dates).sum()
        return numerator.div(scale.where(scale.gt(0)).pow(.5))

    percentile = ranks[field].div(dates.map(counts))
    y = pair[outcome]
    spread = y.where(percentile.gt(.75)).groupby(dates).mean() - y.where(percentile.le(.25)).groupby(dates).mean()
    measured = pd.DataFrame({"ic": daily_correlation(pair), "rank_ic": daily_correlation(ranks),
                             "upper_minus_lower": spread})
    return measured.loc[counts.ge(3)].dropna(subset=["rank_ic"]).rename_axis("date").reset_index()


def _number(value):
    return float(value) if np.isfinite(value) else None


def _sample(frame, bounds, maturity, target):
    first, last = bounds
    return frame.loc[frame.trade_date.between(first, last)
                     & frame[maturity].lt(pd.Timestamp(last) + pd.Timedelta(days=1))
                     & frame[target].notna()]


def _diagnostic(sample, field, target):
    daily = _daily(sample, field, target)
    years = daily.groupby(pd.to_datetime(daily.date).dt.year).rank_ic.mean()
    coverage = float(sample[field].notna().mean()) if len(sample) else 0.0
    deviation = daily.rank_ic.std(ddof=1)
    return {
        "coverage": coverage, "rows": len(sample), "valid_dates": len(daily),
        "ic": _number(daily.ic.mean()), "rank_ic": _number(daily.rank_ic.mean()),
        "rank_icir": _number(daily.rank_ic.mean() / deviation) if deviation > 0 else None,
        "rank_ic_ci95": moving_block_ci(daily.rank_ic),
        "upper_minus_lower": _number(daily.upper_minus_lower.mean()),
        "yearly_rank_ic": {str(y): float(v) for y, v in years.items()},
    }


def _screen(records, development, core_config):
    def strength(row):
        periods = (row["core_calibration"], row["core_confirmation"])
        direction = row["direction"]
        if any(
            result["valid_dates"] < core_config["min_dates_per_period"]
            or result["coverage"] < core_config["min_coverage"]
            or result["rank_ic"] is None or result["rank_ic"] * direction <= 0
            or result["upper_minus_lower"] is None or result["upper_minus_lower"] * direction <= 0
            or sum(x * direction > 0 for x in result["yearly_rank_ic"].values())
            <= len(result["yearly_rank_ic"]) / 2
            for result in periods
        ):
            return None
        return min(result["rank_ic"] * direction for result in periods)

    kept, decisions = [], {}
    eligible = []
    for row in records:
        value = strength(row)
        if value is None:
            decisions[row["factor"]] = {"status": "SCREENED"}
        else:
            eligible.append((value, row["factor"]))
    for value, field in sorted(eligible, key=lambda item: (-item[0], item[1])):
        if len(kept) >= core_config["max_core_features_per_head"]:
            decisions[field] = {"status": "CAPACITY", "score": value}
            continue
        similarities = {prior: _number(_daily(development, field, prior).rank_ic.mean()) for prior in kept}
        redundant = any(rho is not None and abs(rho) >= core_config["redundancy_max_absolute_daily_spearman"]
                        for rho in similarities.values())
        decisions[field] = {"status": "REDUNDANT" if redundant else "CORE", "score": value,
                            "development_daily_spearman": similarities}
        if not redundant:
            kept.append(field)
    return kept, decisions


def prepare(repo, root, opportunities):
    config = read(repo / "configs/round34_r7_v1/core_combinations.json")
    periods = {name: config[name] for name in ("development", "core_calibration", "core_confirmation", "selection")}
    last = pd.Timestamp(periods["selection"][1])
    risk_path = root / "private/strategies" / E0 / "daily_risk.parquet"
    source = {"definition": config, "implementation_sha256": sha256_file(Path(__file__)),
              "risk_sha256": sha256_file(risk_path),
              "opportunities_sha256": sha256_file(root / f"private/opportunities-through-{last.date()}.parquet")}
    for head in HEADS:
        source[f"{head.name}_panel_sha256"] = sha256_file(root / f"data/{head.name}_candidates.parquet")
        source[f"{head.name}_predictions_sha256"] = sha256_file(root / f"private/scopes/{head.name}_base.parquet")
    target = root / "audit/core_factor_freeze.json"
    if target.is_file():
        memo = read(target)
        if memo["identity"] != source:
            raise ValueError("Core factor study identity changed")
        return memo

    stock, chosen = {}, {}
    for head in HEADS:
        eligible = pd.read_parquet(root / f"private/scopes/{head.name}_base.parquet",
                                   filters=[("signal_date", "<=", last)]).rename(columns={"signal_date": "trade_date"})
        panel = pd.read_parquet(root / f"data/{head.name}_candidates.parquet",
                               columns=[*KEYS, *head.features, head.target, head.label_end_column],
                               filters=[("trade_date", "<=", last)])
        # Same head's archived ranking mask on every factor. Maintain the original label and its maturity.
        panel = panel.merge(eligible[KEYS], on=KEYS, validate="one_to_one").replace([np.inf, -np.inf], np.nan)
        samples = {name: _sample(panel, bounds, head.label_end_column, head.target) for name, bounds in periods.items()}
        records = []
        for field in head.features:
            measured = {name: _diagnostic(frame, field, head.target) for name, frame in samples.items()}
            sign = measured["core_calibration"]["rank_ic"]
            records.append({"factor": field, "direction": -1 if sign is not None and sign < 0 else 1, **measured})
        chosen[head.name], decisions = _screen(records, samples["development"], config)
        stock[head.name] = [{**row, **decisions[row["factor"]]} for row in records]

    risk = pd.read_parquet(risk_path, filters=[("signal_date", "<=", last)]).rename(columns={"signal_date": "trade_date"})
    dates = risk.merge(opportunities[["date", "matured_at", "target"]].rename(columns={"date": "trade_date"}),
                       on="trade_date", validate="one_to_one")
    overlay = {}
    for field in RISK_FEATURES:
        overlay[field] = {}
        for name, bounds in periods.items():
            complete = _sample(dates, bounds, "matured_at", "target")[[field, "target"]].dropna()
            x, y = complete[field], complete.target
            overlay[field][name] = {
                "valid_dates": len(complete),
                "spearman": _number(x.corr(y, method="spearman")) if x.nunique() > 1 and y.nunique() > 1 else None,
                "by_binary_state": {str(key): {"dates": len(group), "mean_target": _number(group.target.mean())}
                                    for key, group in complete.groupby(field)} if x.nunique() == 2 else {},
            }

    write_json(root / "audit/baseline_single_factors.json", {"stock": stock, "risk_overlay": overlay})
    memo = {"core_features": chosen, "identity": source}
    freeze(target, memo)
    return memo
