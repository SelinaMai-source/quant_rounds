"""Authenticate fs00263 archive inputs and freeze the v1 execution contract."""

from dataclasses import asdict
import json

import xgboost
import zyquant

from core.local_executor import baseline_fixed_sleeve_config
from core.paths import FS00263_FEATURES, stock_path
from core.round27.io import write_json
from core.round28.contract import digest
from core.stock_readonly import sha256_file

from .contract import ARCHIVE, BACKTEST, ENSEMBLE, SEED_ROOT, SEEDS, TARGET, MATURITY, TRIAL, BASE

KEYS = ["trade_date", "instrument_id"]


def audit(root):
    manifest_path = ARCHIVE / "search_manifest.json"
    report = json.loads(manifest_path.read_text())
    file_items = [manifest_path, ARCHIVE / "registry/trials.json", ENSEMBLE / "ensemble_report.json", BACKTEST]
    reg = next(item for item in json.loads(file_items[1].read_text()) if item["trial_id"] == TRIAL)
    if tuple(json.loads(reg["features_json"])) != FS00263_FEATURES:
        raise AssertionError("registry v1 feature order")
    model_params = {}
    fit_record = []
    archive_ensemble = json.loads((ENSEMBLE / "ensemble_report.json").read_text())
    archive_pred = ENSEMBLE / "predictions.parquet"
    if sha256_file(archive_pred) != archive_ensemble["prediction_sha256"]:
        raise AssertionError("v1 ensemble archive hash mismatch")
    file_items.append(archive_pred)
    for seed in SEEDS:
        at = SEED_ROOT / f"seed{seed}" / TRIAL
        p = at / "training_report.json"
        j = json.loads(p.read_text())
        if (tuple(j["features"]), j["target"], j["label_end_column"], j["ranker"]["random_state"]) != (
            FS00263_FEATURES, TARGET, MATURITY, seed
        ):
            raise AssertionError("v1 training identity mismatch")
        params = {k: v for k, v in j["ranker"].items() if k != "random_state"}
        if model_params and params != model_params:
            raise AssertionError("archived seed-specific parameter drift")
        model_params = params
        key = at / "predictions.parquet"
        if sha256_file(key) != j["prediction_sha256"] or j["prediction_sha256"] != archive_ensemble["inputs"][str(seed)]["sha256"]:
            raise AssertionError("v1 archive seed output hash mismatch")
        file_items += [p, key]
        fit_record.append({"seed": seed, "archived_models": len(list((at / "models").glob("*.json"))),
                           "archive_prediction_sha256": j["prediction_sha256"], "training_report_sha256": sha256_file(p),
                           "archive_predictions": j["prediction_rows"], "fold_count": len(j["folds"])})
    insist = {"objective": "rank:ndcg", "eval_metric": "ndcg@3", "ndcg_exp_gain": True, "n_estimators": 50,
              "max_depth": 2, "learning_rate": .05, "subsample": .8, "colsample_bytree": .8}
    if any(model_params.get(k) != v for k, v in insist.items()):
        raise AssertionError("v1 ranker not n50_d2 .8/.8")
    model_params["rank_n_bins"] = 5
    native = asdict(baseline_fixed_sleeve_config())
    archived_cfg = json.loads(BACKTEST.read_text())["config"]
    if any(native.get(k) != v for k, v in archived_cfg.items()):
        raise AssertionError("baseline_fixed_sleeve_config differs from archived dynamic NAV report")
    panel_paths = {}
    for k in ("training_panel", "candidate_panel"):
        path = stock_path(report[k])
        if sha256_file(path) != report[f"{k}_sha256"]:
            raise AssertionError(f"v1 archived {k} does not match search manifest")
        panel_paths[k] = str(path)
        file_items.append(path)
    payload = {"status": "VERIFIED_ARCHIVED_INPUTS", "base_commit": BASE, "trial": TRIAL,
               "panel_paths": panel_paths, "archive": str(ARCHIVE), "model_params": model_params,
               "native_config": native, "seeds": fit_record, "xgboost": xgboost.__version__, "zyquant": zyquant.__version__,
               "archive_model_reuse": "No persisted models in seed directories; re-fit from hash-verified train panel",
               "archive_execution_source": "native 30% dynamic NAV report, not the earlier static-90k search initialization manifest",
               "source_files": [{"file": str(p), "sha256": sha256_file(p)} for p in file_items]}
    payload["identity_sha256"] = digest(payload)
    write_json(root / "audit/v1_identity.json", payload)
    return payload
