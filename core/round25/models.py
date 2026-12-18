"""Calendar folds, two ranking heads, query-level shrinkage and nested model selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from multiprocessing import get_context

import lightgbm as lgb
import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRanker, XGBRegressor

from core.paths import SIGNAL_END
from core.stock_readonly import ensure_stock_src_on_path

from .common import (
    HEADS,
    KEY,
    MAN,
    OUT,
    PRIV,
    check_composite,
    dump,
    fingerprint,
    frozen,
    research_signature,
    status,
)
from .features import basic_panel, matrices

BASE = {
    "n_estimators": 100,
    "max_depth": 2,
    "learning_rate": 0.05,
    "min_child_weight": 1.0,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "tree_method": "hist",
    "n_jobs": 1,
}
VARS = {"A_RACE": "race_", "A_REGIME": "regime_", "A_TRAP": "trap_", "A_ALL": ""}
LIGHT = {
    "objective": "lambdarank",
    "learning_rate": 0.03,
    "n_estimators": 200,
    "num_leaves": 7,
    "max_depth": 3,
    "min_data_in_leaf": 50,
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "verbosity": -1,
    "seed": 17,
    "n_jobs": 1,
}


def pct(s):
    return s.groupby(level="trade_date").rank(pct=True, method="average")


def design(frame, cols):
    return frame[list(cols)].to_numpy(dtype=np.float32)


def query_decay(days, asof):
    return np.exp2(-((asof - pd.DatetimeIndex(days)).days.to_numpy() / 365.25) / 1.5)


def asymmetric(y):
    return np.where(y < 0, 1.5 * y, y)


def split(hist, h, year, inner):
    from core.r225241_models import fold_slices

    # Use the existing authoritative three-calendar-year mask.
    tr, _, start = fold_slices(
        year,
        hist[h.label_end_column],
        pd.Series(hist.index.get_level_values(0), index=hist.index),
    )
    cutoff = start if inner else pd.Timestamp(year, 1, 1)
    tr &= (hist.index.get_level_values(0) < cutoff) & hist[h.label_end_column].lt(cutoff)
    work = hist.loc[tr].dropna(subset=[h.target, *h.features]).sort_index()
    return work, cutoff


class Query:
    def __init__(self, train, h, cut):
        ensure_stock_src_on_path()
        from first_board_hermes.baseline import daily_relevance

        train = train[train.groupby(level=0)[h.target].transform("size").ge(2)].sort_index()
        if not len(train) or not train[h.label_end_column].lt(cut).all():
            raise ValueError("Empty or immature training group")
        self.frame = train
        self.h = h
        self.groups, self.days = train.index.get_level_values(0).factorize(sort=True)
        self.weights = query_decay(self.days, cut)
        self.relevance = daily_relevance(
            train.reset_index(), target=h.target, n_bins=h.rank_n_bins
        ).to_numpy(np.int32)
        self.y = train[h.target].to_numpy(float)

    def rank(self, test, features, *, sample=False, decay=False):
        X = design(self.frame, features)
        Z = design(test, features)
        output = []
        for seed in MAN["seeds"] if sample else [17]:
            model = XGBRanker(
                **BASE,
                objective="rank:ndcg",
                ndcg_exp_gain=True,
                eval_metric=self.h.eval_metric,
                random_state=seed,
                subsample=0.85 if sample else 1.0,
                colsample_bytree=0.75 if sample else 1.0,
            )
            model.fit(
                X,
                self.relevance,
                qid=self.groups,
                sample_weight=self.weights if decay else None,
                verbose=False,
            )
            output.append(pct(pd.Series(model.predict(Z), index=test.index)))
        return pd.concat(output, axis=1).mean(axis=1)

    def auxiliary(self, test, features):
        x, z = design(self.frame, features), design(test, features)
        # A monotone asymmetry leaves rank buckets unchanged, so estimate its magnitude directly.
        huber = XGBRegressor(
            **BASE,
            objective="reg:pseudohubererror",
            huber_slope=0.05,
            base_score=0.0,
            random_state=17,
        )
        huber.fit(x, asymmetric(self.y))
        hs = pct(pd.Series(huber.predict(z), index=test.index))
        model = lgb.LGBMRanker(**LIGHT, eval_at=[1 if self.h.name == "five" else 2])
        model.fit(x, self.relevance, group=np.bincount(self.groups))
        ls = pct(pd.Series(model.booster_.predict(z, num_threads=1), index=test.index))
        return hs, ls


@lru_cache(maxsize=1)
def panels():
    p, e, x = matrices()
    # Only candidate-observable values are attached to either head.
    z = p[["d1_open_gap", "actual_exit_date", "label_exit_rule_net"]].join(
        e[["tradable", "open_limit_up", "entry", "opening_known"]]
    )
    hist = {h.name: basic_panel(h.name + "_training").join(e[["tradable"]]) for h in HEADS}
    candidates = {h.name: basic_panel(h.name + "_candidate") for h in HEADS}
    return z, hist, candidates, x


def mature_cohort(inner, z, year):
    """Lock the entire eligible field by day before reading any ranking."""
    deadline = pd.Timestamp(year, 1, 1)
    labels = z.reindex(inner.index)
    known = labels.entry.lt(deadline) & labels.opening_known.eq(True)
    mature = labels.actual_exit_date.lt(deadline) & np.isfinite(labels.label_exit_rule_net)
    valid = known & (labels.tradable.eq(False) | (labels.tradable.eq(True) & mature))
    keep = valid.fillna(False).groupby(level=0).transform("all")
    labels = labels.loc[keep].sort_index()
    dates = labels.index.get_level_values(0).unique()
    if not len(dates):
        raise ValueError("No complete inner cohort")
    return labels, dates


def utility(s, labels, dates):
    scores = s.reindex(labels.index)
    if not np.isfinite(scores).all():
        raise ValueError("Missing inner score")
    frame = labels.assign(score=scores).reset_index()
    frame = frame.sort_values(
        KEY[:1] + ["score", "instrument_id"], ascending=[True, False, True]
    )
    frame["r"] = frame.groupby("trade_date").cumcount()
    frame = frame[frame.r.lt(2)].copy()
    net = frame.label_exit_rule_net.where(frame.tradable, 0.0)
    if not np.isfinite(net).all():
        raise ValueError("Unresolved utility outcome")
    amount = net * np.where(frame.r.eq(0), 0.30, 0.10)
    daily = amount.groupby(frame.trade_date).sum()
    if not daily.index.equals(dates):
        raise ValueError("Inner calendars differ")
    return float(daily.mean())


def decision(inner, z, year):
    labels, dates = mature_cohort(inner, z, year)
    costs = {
        b: utility(inner["base"] - b * inner.crash, labels, dates) for b in MAN["lambda_grid"]
    }
    b = max(costs, key=costs.get)
    values = {m: utility(inner[m], labels, dates) for m in ("M1", "M2")}
    values["M3"] = costs[b]
    if not np.isfinite([*values.values(), *costs.values()]).all():
        raise RuntimeError("No admissible inner utility")
    family = max(values, key=values.get)
    return dict(
        year=year,
        chosen=family,
        penalty=b,
        raw_days=inner.index.get_level_values(0).nunique(),
        common_days=len(dates),
        common_rows=len(labels),
        days_sha256=sha256(dates.asi8.tobytes()).hexdigest(),
        **{f"days_{k}": len(dates) for k in (*values, *(f"lambda_{i}" for i in costs))},
        **values,
        **{f"lambda_{k}": v for k, v in costs.items()},
    )


def merge_heads(heads, z):
    first, second = heads
    idx = first.index.intersection(second.index)
    idx = idx[z.d1_open_gap.reindex(idx).ge(-0.01)]
    a, b = first.reindex(idx), second.reindex(idx)
    crash = a.pop("crash")
    # Match the authoritative binary floating-point expression for 10/90.
    out = (1.0 - 0.90) * pct(a) + 0.90 * pct(b)
    out["crash"] = crash
    return out


class EmptyHead(ValueError):
    """Required predictors missing from every name in a prediction head."""


def fold(year, inner=False, external=None, *, probe=None):
    z, history, candidates, added = panels()
    expand = external is not None
    extra = added.join(external) if expand else added
    audit = []
    scores = []
    for h in HEADS:
        train, cut = split(history[h.name], h, year, inner)
        test = candidates[h.name].dropna(subset=h.features)
        end = (
            pd.Timestamp(year, 1, 1)
            if inner
            else min(
                pd.Timestamp(year + 1, 1, 1), pd.Timestamp(SIGNAL_END) + pd.Timedelta(days=1)
            )
        )
        day = test.index.get_level_values(0)
        test = test.loc[(day >= cut) & (day < end)].sort_index()
        if test.empty:
            raise EmptyHead(h.name)
        train = train.join(extra)
        test = test.join(extra)
        original = list(h.features)
        if probe is not None:
            # Perturb after the time split, before selecting any usable columns.
            train.loc[:, list(extra)] = np.nan
            test.loc[:, list(extra)] = probe
        usable = [k for k in extra if train[k].notna().any()]
        cols = original + (usable if expand else [])
        result = pd.DataFrame(index=test.index)
        q = Query(train, h, cut)
        result["base"] = q.rank(test, cols)
        clean = Query(train.loc[train.tradable.eq(True)], h, cut)
        result["M1"] = clean.rank(test, cols, sample=True, decay=True)
        if not inner:
            if expand:
                result["C_EXT_ONLY"] = q.rank(
                    test, original + [k for k in external if k in usable]
                )
            else:
                for name, prefix in VARS.items():
                    result[name] = q.rank(
                        test, original + [k for k in usable if k.startswith(prefix)]
                    )
                result["B_BAG"] = q.rank(test, original, sample=True)
                result["B_CLEAN"] = clean.rank(test, original, sample=True)
        hs, ls = q.auxiliary(test, cols)
        result["B_HUBER"] = 0.5 * (result["base"] + hs)
        result["M2"] = 0.5 * (result["B_HUBER"] + ls)
        if h.name == "five":
            model = XGBClassifier(
                **BASE, objective="binary:logistic", eval_metric="logloss", random_state=17
            )
            model.fit(design(q.frame, cols), (q.y < -0.05).astype(int))
            result["crash"] = model.predict_proba(design(test, cols))[:, 1]
        scores.append(result)
        audit.append(
            {
                "year": year,
                "head": h.name,
                "inner": inner,
                "begin": str(q.days.min().date()),
                "cutoff": str(cut.date()),
                "latest_label": str(q.frame[h.label_end_column].max().date()),
                "train_rows": len(q.frame),
                "queries": len(q.days),
                "usable_additions": len(usable),
                "dropped_additions": len(extra.columns) - len(usable),
                "kept_train_rows": len(clean.frame),
                "test_rows": len(test),
                "first_test": str(test.index.get_level_values(0).min().date()),
            }
        )
    return merge_heads(scores, z), audit


def run_year(task, *, probe=None):
    year, mode = task
    if mode == "external":
        external = pd.read_parquet(PRIV / "composite.parquet")
        if not len(external.columns):
            raise ValueError("No eligible external groups")
    else:
        external = None
    z = panels()[0]
    inner, ia = fold(year, True, external, probe=probe)
    choose = decision(inner, z, year)
    scores, oa = fold(year, False, external, probe=probe)
    scores["M3"] = scores["base"] - choose["penalty"] * scores.crash
    scores["B_INNER"] = scores[choose["chosen"]]
    if mode == "external":
        scores = scores[["C_EXT_ONLY", "B_INNER"]].rename(columns={"B_INNER": "C_FULL"})
    else:
        scores = scores.drop(columns="crash").rename(columns={"base": "refit"})
    if not np.isfinite(scores.to_numpy()).all():
        raise RuntimeError("Nonfinite score")
    print("Predictions frozen", mode, year, len(scores), flush=True)
    return scores, dict(**choose, mode=mode), [dict(**a, mode=mode) for a in ia + oa]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["internal", "external"], default="internal")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 12:
        raise ValueError("Choose 1 to 12 workers")
    if args.mode == "external":
        check_composite()
    tasks = [(year, args.mode) for year in range(2018, 2027)]
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("fork")) as pool:
        results = list(pool.map(run_year, tasks))
    scores = pd.concat([r[0] for r in results]).sort_index()
    if args.mode == "internal":
        ref = frozen()
        if not scores.index.equals(ref.index):
            raise RuntimeError("Reference key mismatch")
        err = (scores.pop("refit") - ref.base).abs()
        dump(
            OUT / "ranker_parity.json",
            {
                "keys": len(err),
                "changed_scores": int(err.gt(1e-12).sum()),
                "max_abs_error": float(err.max()),
            },
        )
        if err.max() > 1e-12:
            raise RuntimeError("Ranker mismatch. No exposure until explained.")
        scores["V5"] = ref.base
    fname = PRIV / (args.mode + ".parquet")
    scores.to_parquet(fname)
    for name, frame in [
        ("inner_selection", pd.DataFrame([r[1] for r in results])),
        ("fold_audit", pd.DataFrame([d for r in results for d in r[2]])),
    ]:
        file = OUT / (name + ".csv")
        if args.mode == "external":
            old = pd.read_csv(file)
            frame = pd.concat([old[old["mode"] == "internal"], frame], ignore_index=True)
        frame.to_csv(file, index=False)
    dump(
        OUT / (args.mode + "_model.json"),
        {
            "prediction_sha256": fingerprint(fname),
            "research_sha256": research_signature(),
            "composite_sha256": fingerprint(PRIV / "composite.parquet")
            if args.mode == "external"
            else None,
            "keys": len(scores),
            "seeded_ranking_fraction": [0.85, 0.75],
            "lgbm": LIGHT,
            "ranker": BASE,
            "score_columns": list(scores),
        },
    )
    status("CHECK_COMMON_COHORT")
