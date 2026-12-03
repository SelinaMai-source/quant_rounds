"""Rolling canonical XGBRanker with comparable masks and fold-specific replacement."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from multiprocessing import get_context
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from first_board_hermes.baseline import RankerConfig, daily_relevance, mean_daily_ndcg, rolling_train_predict
from first_board_hermes.dataset import _attach_labels
from first_board_hermes.labels import attach_exit_aligned_labels

from core.round27.io import write_json, write_parquet
from core.round7.contract import SEEDS, model_parameters
from core.round7.train import assert_seed_rank_invariance, ensemble_rank_pct
from core.stock_readonly import sha256_file

from .contract import BRIDGE, CUTOFF, FEATURES, HEADS, REPLACE_RHO, digest
from .data import load_candidate_inputs
from .factors import KEYS

YEARS = range(2018, 2027)
FOLD_DATA = {}


def frame_digest(frame):
    return hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()).hexdigest()


def maturity(train, year, field):
    # The boundary and the fit sample are independent of forecast labels.
    return train["trade_date"].dt.year.between(year - 3, year - 1) & train[field].lt(pd.Timestamp(year, 1, 1))


def fill_diagnostic_labels(test, root):
    """Restore observable 2026 extension labels only for retrospective diagnostics."""
    market = pd.read_parquet(root / "data" / "market.parquet", filters=[("trade_date", ">=", pd.Timestamp(BRIDGE))])
    days = pd.DatetimeIndex(market["trade_date"].unique()).sort_values()
    cal = pd.DataFrame({"trade_date": days, "cal_idx": np.arange(len(days))})
    sample = test.loc[test["trade_date"].ge(BRIDGE), KEYS].merge(cal, on="trade_date", validate="many_to_one")
    market = market.loc[market["instrument_id"].isin(sample["instrument_id"].unique())]
    market = market.merge(cal, on="trade_date", validate="many_to_one")
    tradable = market["paused"].eq(False) & market["volume"].gt(0)
    market["is_open_limit"] = tradable & market["open"].ge(market["limit_up"] - 1e-4)
    market["is_close_limit_down"] = tradable & market["close"].le(market["limit_down"] + 1e-4)
    five = _attach_labels(sample.copy(), market, cal)
    out, audit = attach_exit_aligned_labels(sample, market)
    return five[KEYS + ["next2_date", "label_e2_net", "label_reject_reason"]].merge(
        out[KEYS + ["actual_exit_date", "label_exit_rule_net", "label_exit_rule_reason"]], on=KEYS,
        validate="one_to_one"), audit


def join_open_gap(frame, gap):
    merged = frame.merge(gap, on=KEYS, how="left", validate="one_to_one")
    on_market = merged["trade_date"].ge("2015-01-01")
    historic = merged["d1_open_gap"]
    recalc = merged["open_gap"]
    both = on_market & historic.notna() & recalc.notna()
    report = {
        "cofinite": int(both.sum()),
        "changed_values": int((both & ~np.isclose(historic, recalc, atol=1e-10, rtol=1e-8)).sum()),
        "old_missing_new_finite": int((on_market & historic.isna() & recalc.notna()).sum()),
        "old_finite_new_missing": int((on_market & historic.notna() & recalc.isna()).sum()),
    }
    merged.loc[on_market, "d1_open_gap"] = recalc.loc[on_market]
    return merged.drop(columns="open_gap"), report


def prepare(project, root):
    paths = pd.read_parquet(root / "factors" / "factor_panel.parquet")
    gaps = pd.read_parquet(root / "data" / "open_gap.parquet")
    tables = load_candidate_inputs(project / "result/round27/prepared")
    labels, label_audit = fill_diagnostic_labels(tables["five"][1], root)
    label_audit["five_reasons"] = labels["label_reject_reason"].value_counts().to_dict()
    label_audit["late_outcomes"] = "Five horizon / Ten no executable close through cutoff are pending where applicable."
    write_json(root / "audit" / "extension_label_audit.json", label_audit)
    reports, gap_frame = {}, None
    for name, head in HEADS.items():
        train, test = tables[name]
        train, fit_report = join_open_gap(train, gaps)
        test, test_report = join_open_gap(test, gaps)
        reports[name] = {"train": fit_report, "predict": test_report}
        history = test.loc[test["trade_date"].lt(BRIDGE)]
        forward = test.loc[test["trade_date"].ge(BRIDGE)].drop(columns=[head.target, head.label_end_column])
        forward = forward.merge(labels[KEYS + [head.target, head.label_end_column]], on=KEYS, validate="one_to_one")
        test = pd.concat([history, forward], ignore_index=True)
        test[head.label_end_column] = pd.to_datetime(test[head.label_end_column])
        test.loc[test[head.label_end_column].gt(CUTOFF), [head.target, head.label_end_column]] = [np.nan, pd.NaT]
        train = train.merge(paths, on=KEYS, how="left", validate="one_to_one")
        test = test.merge(paths, on=KEYS, how="left", validate="one_to_one")
        train = train.loc[train["trade_date"].dt.year.between(2015, 2025)].replace([np.inf, -np.inf], np.nan)
        train = train.dropna(subset=[*head.features, head.target]).sort_values(KEYS).reset_index(drop=True)
        test = test.loc[test["trade_date"].dt.year.between(2018, 2026)].replace([np.inf, -np.inf], np.nan)
        write_parquet(root / "private" / f"{name}_diagnostics.parquet", test)
        if gap_frame is None:
            gap_frame = test[KEYS + ["d1_open_gap"]].rename(columns={"trade_date": "signal_date"})
        test = test.dropna(subset=list(head.features)).sort_values(KEYS).reset_index(drop=True)
        reports[name]["candidate_rows_scored"] = len(test)
        for year in YEARS:
            subset = train.loc[maturity(train, year, head.label_end_column)]
            grouped = subset.groupby("trade_date")["instrument_id"].transform("size")
            subset = subset.loc[grouped.ge(2)].reset_index(drop=True)
            predict = test.loc[test["trade_date"].dt.year.eq(year)].reset_index(drop=True)
            if subset.empty or predict.empty:
                raise RuntimeError(f"empty {name}/{year} training/prediction sample")
            FOLD_DATA[(name, year)] = (subset, predict)
    write_json(root / "audit" / "open_information_audit.json", reports)
    write_parquet(root / "private" / "gaps.parquet", gap_frame)


def correlation_plan(root, factor_features=FEATURES):
    records = []
    choices = {}
    for (name, year), (train, _) in FOLD_DATA.items():
        cols = HEADS[name].features
        for factor, feature in factor_features.items():
            values = [train[feature].corr(train[col], method="spearman") for col in cols]
            nearest = max(range(len(cols)), key=lambda col_idx: abs(values[col_idx]) if np.isfinite(values[col_idx]) else -1)
            high = values[nearest]
            drop = cols[nearest] if np.isfinite(high) and abs(high) >= REPLACE_RHO else None
            choices[(name, year, factor)] = drop
            for idx, col in enumerate(cols):
                records.append({"head": name, "forecast_year": year, "factor": factor, "legacy": col,
                                "train_rows": len(train), "pairs": int(train[[feature, col]].notna().all(axis=1).sum()),
                                "fold_signed_rho": values[idx], "fold_abs_rho": abs(values[idx]),
                                "nearest": idx == nearest, "dropped": col == drop,
                                "status": "TRIGGERED" if drop else "BELOW_THRESHOLD"})
    pd.DataFrame(records).to_csv(root / "factors" / "training_correlations.csv", index=False)
    return choices


def fit_variant(payload):
    job, training, candidates, root, version, resume = payload
    name, year, variant, add, drop = job
    head = HEADS[name]
    active = [col for col in head.features if col != drop] + ([add] if add else [])
    added = [add] if add else []
    dropped = [drop] if drop else []
    fit_columns = KEYS + [head.target, head.label_end_column] + active
    identity = {
        "data_version": version, "year": year, "head": name, "label": head.target,
        "maturity_column": head.label_end_column, "added": added, "dropped": dropped,
        "feature_order": active, "feature_set_hash": digest(active),
        "fit_values_sha256": frame_digest(training[fit_columns]),
        "forecast_values_sha256": frame_digest(candidates[KEYS + active]),
        "factory_sha256": sha256_file(Path(__file__).resolve().parents[2] / "src/first_board_hermes/baseline.py"),
    }
    fit_mask_sha = frame_digest(training[KEYS])
    forecast_mask_sha = frame_digest(candidates[KEYS])
    frames, records = [], []
    for seed in SEEDS:
        params = model_parameters(seed)
        params.update(eval_metric=head.eval_metric, rank_n_bins=head.rank_n_bins)
        allowed = {item.name for item in fields(RankerConfig)}
        config = RankerConfig(**{key: value for key, value in params.items() if key in allowed})
        cache_id = digest({**identity, "seed": seed, "parameters": params})
        path = root / "private" / "models" / cache_id
        pred_path = path / "predictions.parquet"
        model_path = path / "models" / f"xgbranker_{year-3}_{year-1}_to_{year}.json"
        meta_path = path / "training_report.json"
        if resume and all(p.is_file() for p in (pred_path, meta_path, model_path)):
            prediction, report = pd.read_parquet(pred_path), json.loads(meta_path.read_text())
        else:
            prediction, report = rolling_train_predict(
                training, candidates, path, features=active, first_prediction_year=year,
                last_prediction_year=year, config=config, target=head.target, label_end_column=head.label_end_column,
                native_nan_features=added, required_features=head.features,
            )
        if len(prediction) != len(candidates) or report["folds"][0]["train_rows"] != len(training):
            raise RuntimeError(f"control sample changed in {name} {year} {variant}")
        frames.append(prediction)
        records.append({**identity, "variant": variant, "seed": seed, "cache_id": cache_id,
                        "train_rows": len(training), "train_days": training["trade_date"].nunique(),
                        "train_first": training["trade_date"].min(), "train_last": training["trade_date"].max(),
                        "max_label_maturity": training[head.label_end_column].max(),
                        "forecast_rows": len(candidates), "fit_mask_sha256": fit_mask_sha,
                        "forecast_mask_sha256": forecast_mask_sha,
                        "train_added_nonmissing": int(training[add].notna().sum()) if add else None,
                        "forecast_added_nonmissing": int(candidates[add].notna().sum()) if add else None,
                        "prediction_sha256": sha256_file(pred_path), "model_sha256": sha256_file(model_path)})
    assert_seed_rank_invariance(frames)
    ensemble = ensemble_rank_pct(frames)
    score = ensemble.merge(candidates[KEYS + [head.target]].rename(columns={"trade_date": "signal_date"}),
                           on=["signal_date", "instrument_id"], validate="one_to_one")
    score = score.dropna(subset=[head.target]).rename(columns={"signal_date": "trade_date"})
    score["relevance"] = daily_relevance(score, target=head.target, n_bins=head.rank_n_bins)
    day_ranks = score.groupby("trade_date")[["score", head.target]].rank()
    ics = day_ranks.assign(date=score["trade_date"]).groupby("date").apply(
        lambda x: x["score"].corr(x[head.target]) if len(x) >= 5 and x["score"].nunique() > 1
        and x[head.target].nunique() > 1 else np.nan, include_groups=False)
    oof = {"head": name, "year": year, "variant": variant, "forecast_rows": len(ensemble),
           "source_candidates": len(candidates), "labeled_rows": len(score), "valid_ic_days": int(ics.notna().sum()),
           "rank_ic": float(ics.mean()), "ndcg": mean_daily_ndcg(score.rename(columns={"trade_date": "signal_date"}), k=int(head.eval_metric[-1])),
           "ensemble_sha256": frame_digest(ensemble)}
    print(f"fit {name}/{year}/{variant}: {len(training)} train, {len(ensemble)} scores", flush=True)
    return (name, year, variant), ensemble, records, oof


def train_all(project, root, jobs, resume):
    version = json.loads((root / "audit" / "preregistration.json").read_text())["input_data_version"]
    prepare(project, root)
    choices = correlation_plan(root)
    tasks = [(head, year, "base", None, None) for head in HEADS for year in YEARS]
    tasks += [(head, year, factor, feature, None) for head in HEADS for year in YEARS
              for factor, feature in FEATURES.items()]
    tasks += [(head, year, f"{factor}_{mode}", FEATURES[factor] if mode == "replace" else None, col)
              for (head, year, factor), col in choices.items() if col is not None
              for mode in ("remove", "replace")]
    scores, fits, oof = {}, [], []
    # Arrow and the minute parity audit start native threads before fitting.
    # Spawn prevents inheriting a locked OpenMP or Arrow runtime.
    payloads = ((job, *FOLD_DATA[job[:2]], root, version, resume) for job in tasks)
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
        for key, frame, audit, metric in pool.map(fit_variant, payloads):
            scores[key] = frame
            fits.extend(audit)
            oof.append(metric)
    scopes = {}
    for name, head in HEADS.items():
        for variant in ["base", *FEATURES]:
            scopes[(name, variant)] = pd.concat([scores[name, year, variant] for year in YEARS], ignore_index=True)
        for factor in FEATURES:
            for mode in ("remove", "replace"):
                variant = f"{factor}_{mode}"
                if any(choices[name, year, factor] for year in YEARS):
                    scopes[(name, variant)] = pd.concat(
                        [scores.get((name, year, variant), scores[name, year, "base"]) for year in YEARS], ignore_index=True)
    for (name, variant), frame in scopes.items():
        write_parquet(root / "private" / "scopes" / f"{name}_{variant}.parquet", frame)
    pd.DataFrame(fits).to_csv(root / "audit" / "model_hashes.csv", index=False)
    pd.DataFrame(oof).to_csv(root / "factors" / "head_oof.csv", index=False)
