"""Point-in-time R7 signals and development-only conditional metrics."""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coalpha.data import OHLCV, coverage
from coalpha.fitness import metrics
from core.round34_r7_v1.baseline import E0
from core.round7.contract import FIVE_FEATURES

SCORES = ["score_five", "score_ten", "score_fused"]
CONTROLS_DAY = ["auction_score", "style_score", "market_up_ratio", "market_limit_count", "up_count_ma20",
                "breadth_pass", "allocation_multiplier"]
KEYS = ["date", "instrument_id"]


def inputs(root, last):
    # Inputs are regular daily histories. R7-specific values are attached only on their observation dates.
    last = pd.Timestamp(last)
    quotes = pd.read_parquet(root / "data/market.parquet", columns=["trade_date", "instrument_id", *OHLCV, "paused"],
                             filters=[("trade_date", "<=", last)]).rename(columns={"trade_date": "date"})
    risk = pd.read_parquet(root / "private/strategies" / E0 / "daily_risk.parquet",
                           filters=[("signal_date", "<=", last)]).rename(columns={"signal_date": "date"})
    usable = ~quotes.paused.fillna(True) & quotes[OHLCV].notna().all(axis=1)
    bars = quotes.loc[usable].sort_values(KEYS)
    raw_ret = bars.groupby("instrument_id", sort=False).close.pct_change(fill_method=None)
    cross = bars[["date", "close", "open", "volume"]].assign(ret=raw_ret)
    day = cross.groupby("date", sort=True).agg(
        market_median_return=("ret", "median"), market_dispersion=("ret", "std"),
        market_down_tail=("ret", lambda a: a.quantile(.10)),
        market_up_tail=("ret", lambda a: a.quantile(.90)),
        market_turnover_proxy=("volume", "sum"),
    ).reset_index()
    day = day.merge(risk[["date", *CONTROLS_DAY]], on="date", how="left", validate="one_to_one")
    # Each date uses its observed tradable market. Restrict to the R7 opportunity
    # set only when matching scores to archived candidate and training keys.
    stock = bars[KEYS + OHLCV].merge(
        day[["date", "market_median_return", "market_dispersion", "market_down_tail"]],
        on="date", how="left", validate="many_to_one")
    members = pd.read_parquet(root / "data/ten_candidates.parquet", columns=["trade_date", "instrument_id"],
                              filters=[("trade_date", "<=", last)]).rename(columns={"trade_date": "date"})
    stock["r7_candidate"] = pd.MultiIndex.from_frame(stock[KEYS]).isin(pd.MultiIndex.from_frame(members[KEYS]))
    opening = pd.read_parquet(root / "data/opening_quotes.parquet",
                              filters=[("entry_date", "<=", last)],
                              columns=["trade_date", "instrument_id", "known_gap"]).rename(
                                  columns={"trade_date": "date", "known_gap": "d1_open_gap"})
    stock = stock.merge(opening, on=KEYS, how="left", validate="one_to_one")
    return {"stock": stock, "day": day}


def input_audit(root, development_end, selection_end):
    short, long = (inputs(root, end) for end in (development_end, selection_end))
    stable = {}
    for name in short:
        # The last signal can use the following session's opening information.
        earlier = short[name].loc[short[name].date.lt(development_end)].reset_index(drop=True)
        later = long[name].loc[long[name].date.lt(development_end)].reset_index(drop=True)
        pd.testing.assert_frame_equal(earlier, later, check_exact=True)
        stable[name] = len(earlier)
    quotes = pd.read_parquet(root / "data/market.parquet", columns=["paused", *OHLCV],
                             filters=[("trade_date", "<=", pd.Timestamp(selection_end))])
    paused = quotes.paused.eq(True).fillna(False)
    unknown = quotes.paused.isna() | quotes[OHLCV].isna().any(axis=1)
    labels = pd.read_parquet(root / "data/ten_candidates.parquet", columns=["label_exit_rule_net", "actual_exit_date"],
                             filters=[("trade_date", "<=", pd.Timestamp(selection_end))])
    return {"development_end": development_end, "selection_end": selection_end,
            "prefix_equal_rows": stable, "market_rows": len(quotes),
            "matched_r7_stock_date_rows": int(long["stock"].r7_candidate.sum()),
            "known_pauses": int(paused.sum()), "unavailable_quote_rows": int((~paused & unknown).sum()),
            "ten_candidate_rows": len(labels), "ten_missing_exit_or_label": int(labels.isna().any(axis=1).sum()),
            "ten_exits_after_cutoff": int(labels.actual_exit_date.gt(pd.Timestamp(selection_end)).sum())}


def stock_labels(root, last, scores=None):
    end = pd.Timestamp(last)
    filters = [("trade_date", "<=", end)]
    ten = pd.read_parquet(root / "data/ten_candidates.parquet", filters=filters).rename(columns={"trade_date": "date"})
    train = pd.read_parquet(root / "data/ten_train.parquet", filters=filters).rename(columns={"trade_date": "date"})
    five = pd.read_parquet(root / "data/five_candidates.parquet", columns=["trade_date", "instrument_id", "g0_amount_log"],
                           filters=filters).rename(columns={"trade_date": "date"})
    targets = ten.merge(five, on=KEYS, how="left", validate="one_to_one")
    if scores is None:
        scores = {"fused": pd.read_parquet(root / "private/strategies" / E0 / "pre_risk_fused.parquet",
                                           filters=[("signal_date", "<=", end)])}
        for head in ("five", "ten"):
            scores[head] = pd.read_parquet(root / "private/scopes" / f"{head}_base.parquet",
                                           filters=[("signal_date", "<=", end)])
    pre = scores["fused"][["signal_date", "instrument_id", "score"]].rename(
        columns={"signal_date": "date", "score": "score_fused"})
    for head in ("five", "ten"):
        prediction = scores[head][["signal_date", "instrument_id", "score"]]
        pre = pre.merge(prediction.rename(columns={"signal_date": "date", "score": f"score_{head}"}),
                        on=KEYS, validate="one_to_one")
    targets = targets.merge(pre, on=KEYS, validate="one_to_one")
    features = train.merge(five, on=KEYS, how="left", validate="one_to_one").merge(
        pre, on=KEYS, how="left", validate="one_to_one")
    return targets, features


def _regressor():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), Ridge(alpha=10))


def _stock_slice(frame, first, last):
    return frame.loc[frame.date.between(first, last) & frame.actual_exit_date.lt(pd.Timestamp(last) + pd.Timedelta(days=1))
                     & frame.label_exit_rule_net.notna()]


def stock_fitness(values, targets, train, first, last, direction=None, core_fields=FIVE_FEATURES):
    frame = _stock_slice(targets, first, last).merge(values, on=KEYS, how="left", validate="one_to_one")
    fitting = train.merge(values, on=KEYS, how="left", validate="one_to_one")
    controls = list(core_fields) + SCORES
    frame = frame.replace([np.inf, -np.inf], np.nan)
    fitting = fitting.replace([np.inf, -np.inf], np.nan)
    results = []
    for year, block in frame.dropna(subset=["value"]).groupby(frame.date.dt.year):
        cutoff = pd.Timestamp(year, 1, 1)
        prior = fitting.loc[fitting.date.ge(pd.Timestamp(year-3, 1, 1)) & fitting.date.lt(cutoff)
                            & fitting.actual_exit_date.lt(cutoff)].dropna(subset=["label_exit_rule_net", "value", *SCORES])
        if len(prior) < 100:
            continue
        alpha = _regressor().fit(prior[controls], prior.value)
        returns = _regressor().fit(prior[controls], prior.label_exit_rule_net)
        adjusted = block[KEYS].assign(value=block.value - alpha.predict(block[controls]),
                                       target=block.label_exit_rule_net - returns.predict(block[controls]))
        results.append(adjusted)
    raw = metrics(frame.rename(columns={"label_exit_rule_net": "target"}), with_mi=False)
    partial = metrics(pd.concat(results, ignore_index=True), with_mi=False) if results else {"rank_ic": None, "valid_dates": 0}
    score = partial["rank_ic"]
    if direction is None:
        direction = -1 if score is not None and score < 0 else 1
    rel = {}
    for name in controls:
        pairs = frame[["date", "value", name]].dropna()
        pooled = pairs.value.corr(pairs[name], method="spearman") if pairs.value.nunique() > 1 and pairs[name].nunique() > 1 else np.nan
        per_day = [part.value.rank().corr(part[name].rank()) for _, part in pairs.groupby("date")
                   if len(part) >= 3 and part.value.nunique() > 1 and part[name].nunique() > 1]
        rel[name] = {"pooled_spearman": float(pooled) if np.isfinite(pooled) else None,
                     "daily_mean_spearman": float(np.mean(per_day)) if per_day else None,
                     "valid_dates": len(per_day)}
    return {"direction": direction, "objective": score * direction if score is not None else None,
            "valid_dates": partial["valid_dates"], "raw": raw, "conditional": partial, "redundancy": rel,
            "coverage": coverage(frame)}


def _timing_slice(factor, opportunities, first, last):
    dates = opportunities.date.between(first, last)
    eligible = (opportunities.allocation_multiplier.gt(0) if factor.timing == "T1"
                else opportunities.allocation_multiplier.eq(0))
    matured = opportunities.matured_at.lt(pd.Timestamp(last) + pd.Timedelta(days=1))
    return opportunities.loc[dates & eligible & matured]


def timing_fitness(factor, values, opportunities, first, last, *, direction=None, threshold=None, controls=None):
    target = "downside" if factor.timing == "T1" else "target"
    sample = _timing_slice(factor, opportunities, first, last)
    frame = sample.merge(values[["date", "value"]], on="date", how="left", validate="one_to_one")
    known = frame.dropna(subset=["value", target]).copy()
    rho = known.value.corr(known[target], method="spearman") if known.value.nunique() > 1 and known[target].nunique() > 1 else np.nan
    if direction is None:
        direction = -1 if np.isfinite(rho) and rho < 0 else 1
    signal = known.value * direction
    if threshold is None and len(signal):
        threshold = float(signal.quantile(.8))
    active = signal.ge(threshold) if threshold is not None else pd.Series(False, index=signal.index)
    difference = known.loc[active, target].mean() - known.loc[~active, target].mean()
    relation, conditional = {}, None
    if controls is not None:
        base = controls[["date", *CONTROLS_DAY]].merge(values, on="date", validate="one_to_one")
        base = base.merge(opportunities[["date", target, "matured_at"]], on="date", validate="one_to_one")
        summary = known[["date", target, "value"]].merge(controls[["date", *CONTROLS_DAY]],
                                                         on="date", validate="one_to_one")
        residuals = []
        for year, block in summary.groupby(summary.date.dt.year):
            cutoff = pd.Timestamp(year, 1, 1)
            prior = base.loc[base.date.lt(cutoff) & base.matured_at.lt(cutoff)].dropna(subset=["value", target])
            prior = prior.loc[prior.allocation_multiplier.gt(0) if factor.timing == "T1"
                              else prior.allocation_multiplier.eq(0)]
            if len(prior) < 60:
                continue
            f = _regressor().fit(prior[CONTROLS_DAY], prior.value)
            y = _regressor().fit(prior[CONTROLS_DAY], prior[target])
            residuals.append(pd.DataFrame({"value": block.value - f.predict(block[CONTROLS_DAY]),
                                           "target": block[target] - y.predict(block[CONTROLS_DAY])}))
        if residuals:
            pooled = pd.concat(residuals)
            if pooled.value.nunique() > 1 and pooled.target.nunique() > 1:
                conditional = float(direction * pooled.value.corr(pooled.target, method="spearman"))
        for control in CONTROLS_DAY:
            complete = summary[["value", control]].dropna()
            relation[control] = float(complete.value.corr(complete[control], method="spearman")) if (
                complete.value.nunique() > 1 and complete[control].nunique() > 1
            ) else None
    return {"direction": direction, "threshold": threshold, "active": int(active.sum()),
            "inactive": int((~active).sum()), "valid_dates": len(known),
            "objective": float(difference) if np.isfinite(difference) else None,
            "spearman": float(rho) * direction if np.isfinite(rho) else None,
            "conditional_spearman": conditional, "redundancy": relation,
            "coverage": coverage(frame, keys=["date"])}



def comparison_sample(factor, values, targets, opportunities, first, last, direction):
    """Align the report sample to the same mature observations used for selection."""
    if factor.kind == "TIMING_DAY":
        key = ["date"]
        target = "downside" if factor.timing == "T1" else "target"
        dated = _timing_slice(factor, opportunities, first, last)
        sample = dated.loc[dated[target].notna(), key]
    else:
        key = KEYS
        sample = _stock_slice(targets, first, last)[key]
    matched = sample.merge(values[key + ["value"]], on=key, validate="one_to_one")
    matched["value"] *= direction
    return matched.loc[np.isfinite(matched.value)]


def shortlisted_similarity(rules, samples):
    """Describe similarity between comparable finalists without using check-period data."""
    output = []
    for left, right in combinations(rules, 2):
        left_timing = left.get("timing")
        if left_timing != right.get("timing"):
            continue
        first, second = left["factor_id"], right["factor_id"]
        keys = ["date"] if left_timing else KEYS
        matched = samples[first].merge(samples[second], on=keys, suffixes=("_first", "_second"),
                                       validate="one_to_one")

        def spearman(frame, minimum):
            a, b = frame.value_first, frame.value_second
            if len(frame) < minimum or a.nunique() < 2 or b.nunique() < 2:
                return None
            value = a.corr(b, method="spearman")
            return float(value) if np.isfinite(value) else None

        daily = []
        if not left_timing:
            daily = [rho for _, group in matched.groupby("date")
                     if (rho := spearman(group, 3)) is not None]
        output.append({
            "first": first, "second": second, "basis": left_timing or "eligible_stock_candidates",
            "shared_rows": len(matched), "shared_dates": int(matched.date.nunique()),
            "pooled_spearman": spearman(matched, 3),
            "mean_daily_spearman": float(np.mean(daily)) if daily else None,
            "daily_spearman_dates": len(daily),
        })
    return output


def apply_timing(alpha, risk, values, rule):
    dates = alpha.signal_date
    old = dates.map(risk.set_index("signal_date").allocation_multiplier)
    if old.isna().any():
        raise ValueError("Timing plan cannot align original risk")
    hit = dates.map(values.set_index("date").value).mul(rule["direction"]).ge(rule["threshold"])
    if rule["timing"] == "T1":
        allocation = old.mask(hit & old.gt(0), old * .5)
    else:
        allocation = old.mask(hit & old.eq(0), .25)
    return alpha.assign(allocation_multiplier=allocation).loc[allocation.gt(0)].reset_index(drop=True)
