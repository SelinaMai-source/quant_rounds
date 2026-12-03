"""Resolve the vendor minute feature before opening the training results."""

import numpy as np
import pandas as pd
from xgboost import XGBRanker

from core.paths import stock_path
from core.round27.features import _px_amount_corr
from core.round27.io import write_json
from core.stock_readonly import sha256_file

from .contract import BRIDGE, HEADS
from .data import dated
from .factors import KEYS

FIELD = "g_prim_px_vol_corr"
SAMPLES = (
    ("20130104-20211231", "first_board_amazingdata_minute_2013_2021_v1",
     ["2013-06-03", "2015-06-01", "2016-07-01", "2018-06-01", "2020-07-24", "2021-12-30"]),
    ("20220104-20260724", "first_board_amazingdata_minute_v2_structural_fill",
     ["2022-04-01", "2023-06-01", "2024-05-10", "2025-05-20", "2026-06-30",
      "2026-07-01", "2026-07-02", "2026-07-24"]),
)


def _distribution(values):
    numeric = values.dropna()
    return {"finite": len(numeric), "missing": int(values.isna().sum()),
            "mean": numeric.mean() if len(numeric) else None,
            "std": numeric.std() if len(numeric) > 1 else None,
            "q05": numeric.quantile(.05) if len(numeric) else None,
            "median": numeric.median() if len(numeric) else None,
            "q95": numeric.quantile(.95) if len(numeric) else None}


def _variants(block):
    minute = block.sort_values("bar_time")
    close = minute["close"].astype(float)
    amount = minute["amount"].astype(float)
    volume = minute["volume"].astype(float)
    def corr(a, b):
        return a.corr(b) if a.std() > 0 and b.std() > 0 else np.nan
    return {
        "log_diff_amount": _px_amount_corr(minute),
        "log_diff_volume": corr(np.log(close).diff(), volume),
        "return_amount": corr(close.pct_change(fill_method=None), amount),
        "level_volume": corr(close, volume),
    }


def definition(project, out):
    rows, samples = [], []
    for window, cached, dates in SAMPLES:
        path = stock_path(f"data/factor_cache/{cached}/factors.parquet")
        cache = dated(pd.read_parquet(path, columns=KEYS + [FIELD]))
        source = stock_path(f"data/source_snapshots/amazingdata-cn-a-close-limit-min1-{window}-v1/minute_bars")
        for day in dates:
            snapshot = source / f"trade_date={day}" / "part.parquet"
            if not snapshot.exists():
                continue
            minutes = pd.read_parquet(snapshot, columns=[*KEYS, "bar_time", "close", "volume", "amount"])
            result = pd.DataFrame([{"instrument_id": instrument, **_variants(block)}
                                   for instrument, block in minutes.groupby("instrument_id")])
            result["trade_date"] = pd.Timestamp(day)
            at = cache.loc[cache["trade_date"].eq(day)]
            actual = result.merge(at, on=KEYS, how="outer", validate="one_to_one")
            rows.append(actual.assign(vintage=window))
            samples.append({"trade_date": day, "vintage": window, "minute_rows": len(minutes),
                            "minute_sha256": sha256_file(snapshot), "cache_sha256": sha256_file(path)})
    evidence = pd.concat(rows, ignore_index=True)
    pd.DataFrame(samples).to_csv(out / "minute_sample_sources.csv", index=False)
    summary, prediction_checks = [], []
    for group, block in evidence.groupby("vintage"):
        for col in ("log_diff_amount", "log_diff_volume", "return_amount", "level_volume"):
            pairs = block[[FIELD, col]].dropna()
            delta = (pairs[FIELD] - pairs[col]).abs()
            summary.append({"vintage": group, "candidate_formula": col, "pairs": len(pairs),
                            "within_1e_7": int(delta.le(1e-7).sum()), "max_abs": delta.max(),
                            "mae": delta.mean(), "cache": _distribution(block[FIELD]),
                            "recomputed": _distribution(block[col])})
    legacy = dated(pd.read_parquet(HEADS["ten"].panel_dir / "candidate_panel.parquet",
                                   columns=KEYS + list(HEADS["five"].features)))
    r27 = dated(pd.read_parquet(project / "result/round27/prepared/candidates.parquet"))
    overlap = r27.loc[r27["trade_date"].lt(BRIDGE), KEYS + list(HEADS["five"].features)].merge(
        legacy, on=KEYS, how="outer", indicator=True, suffixes=("_forward", "_legacy"), validate="one_to_one")
    shared = overlap.loc[overlap["_merge"].eq("both")]
    compare = {col: int((~np.isclose(shared[f"{col}_forward"], shared[f"{col}_legacy"],
                                    equal_nan=True, atol=1e-10, rtol=1e-8)).sum())
               for col in HEADS["five"].features}
    audited_inputs = pd.concat([legacy.loc[legacy["trade_date"].lt(BRIDGE)],
                                r27.loc[r27["trade_date"].ge(BRIDGE), legacy.columns]])
    model_panel = audited_inputs.merge(evidence, on=KEYS, suffixes=("", "_cache"), validate="one_to_one")
    for head_name, head in HEADS.items():
        cols = list(head.features)
        model_rows = model_panel.dropna(subset=cols + ["log_diff_amount"])
        for year, block in model_rows.groupby(model_rows["trade_date"].dt.year):
            root = project / f"result/round7/models/{head_name}/seed17/models"
            path = root / f"xgbranker_{year-3}_{year-1}_to_{year}.json"
            if not path.exists():
                continue
            model = XGBRanker(n_jobs=2)
            model.load_model(path)
            before = model.predict(block[cols].to_numpy(dtype=np.float32))
            orig_rank = pd.Series(before, index=block.index).groupby(block["trade_date"]).rank()
            for method in ("log_diff_amount", "level_volume"):
                after = model.predict(block[cols].assign(**{FIELD: block[method]}).to_numpy(dtype=np.float32))
                rank = pd.Series(after, index=block.index).groupby(block["trade_date"]).rank()
                prediction_checks.append({"head": head_name, "year": int(year), "method": method,
                                          "pairs": len(block), "changed_scores": int((before != after).sum()),
                                          "changed_ranks": int((orig_rank != rank).sum()),
                                          "max_abs_score_change": float(np.abs(before - after).max()),
                                          "model_sha256": sha256_file(path)})
    pd.DataFrame(prediction_checks).to_csv(out / "minute_prediction_impact.csv", index=False)
    log_amount = [record for record in summary if record["candidate_formula"] == "log_diff_amount"]
    resolved = all(record["pairs"] and record["within_1e_7"] == record["pairs"] for record in log_amount)
    result = {
        "status": "DOCUMENTATION_ERROR" if resolved else "DEFINITION_UNRESOLVED",
        "formula_evidence": summary, "overlap_rows": len(shared), "overlap_mismatches_by_feature": compare,
        "shared_first": str(shared["trade_date"].min().date()), "shared_last": str(shared["trade_date"].max().date()),
        "frozen_panel_last_date": str(legacy["trade_date"].max().date()),
        "first_rebuilt_candidate_date": str(r27.loc[r27["trade_date"].ge(BRIDGE), "trade_date"].min().date()),
        "prediction_checks": len(prediction_checks),
    }
    write_json(out / "minute_definition.json", result)
    return result
