"""Cross-check saved account artifacts and train-time identities before publication."""

import json

import numpy as np
import pandas as pd

from core.round27.io import write_json
from core.stock_readonly import sha256_file

from .contract import COSTS, HEADS, MAIN, STAGES, digest


def verify(root):
    fitting = pd.read_csv(root / "audit" / "model_hashes.csv")
    if fitting["cache_id"].duplicated().any():
        raise AssertionError("model cache identities must be unique for each trained head/year/variant/seed")
    for column in ("fit_mask_sha256", "forecast_mask_sha256"):
        if (fitting.groupby(["head", "year"])[column].nunique() != 1).any():
            raise AssertionError(f"unmatched {column} between controls and variants")
    if not (pd.to_datetime(fitting["max_label_maturity"]).dt.year < fitting["year"]).all():
        raise AssertionError("an immature training label was included")
    models = root / "private" / "models"
    for row in fitting.itertuples():
        local = models / row.cache_id
        model = local / "models" / f"xgbranker_{row.year-3}_{row.year-1}_to_{row.year}.json"
        if sha256_file(model) != row.model_sha256 or sha256_file(local / "predictions.parquet") != row.prediction_sha256:
            raise AssertionError(f"model or prediction artifact hash mismatch: {row.cache_id}")
    core = fitting.loc[fitting["variant"].isin(["base", "F1", "F2", "F3"])]
    expected = 9 * len(HEADS) * 4 * 5
    if len(core) != expected:
        raise AssertionError(f"expected {expected} main seed fits, have {len(core)}")
    decisions = {}
    books = []
    for stage in STAGES:
        folder = root / stage
        status = json.loads((folder / "book_index.json").read_text())
        actual = {(row["experiment"], row["fee"]) for row in status if row["status"] == "COMPLETE"}
        required = {(trial, fee) for trial in MAIN for fee in COSTS}
        if not required.issubset(actual):
            raise AssertionError(f"incomplete main matrix for {stage}")
        for row in status:
            run = folder / "books" / row["fee"] / row["experiment"]
            for filename, meta in row["books"].items():
                file = run / filename
                if sha256_file(file) != meta["sha256"]:
                    raise AssertionError(f"altered book artifact {stage}/{row['experiment']}/{filename}")
                books.append({"stage": stage, "fee": row["fee"], "experiment": row["experiment"],
                              "server_relative_path": str(file.relative_to(root)), **meta})
            nav = pd.read_parquet(run / "nav.parquet")
            if not np.allclose(nav["total_asset"], nav["cash"] + nav["market_value"], atol=1e-6, rtol=0):
                raise AssertionError(f"cash + market value does not foot {stage}/{row['experiment']}")
            terminal = pd.read_parquet(run / "terminal.parquet")
            if len(terminal):
                if not terminal["trade_date"].eq(nav["trade_date"].iloc[-1]).all():
                    raise AssertionError("terminal positions valued beyond their account cutoff")
                if not np.isclose(terminal["market_value"].sum(), nav["market_value"].iloc[-1]):
                    raise AssertionError("terminal position mark does not reconcile to NAV")
            trades = pd.read_parquet(run / "trades.parquet")
            costs = pd.read_parquet(run / "costs.parquet")
            taxes = costs.loc[costs["side"].eq("sell")].merge(
                trades[["cohort_id", "instrument_id", "exit_quantity", "exit_price"]],
                on=["cohort_id", "instrument_id"], validate="one_to_one",
            )
            if len(taxes):
                sell = taxes["exit_quantity"] * taxes["exit_price"]
                rule = np.where(taxes["trade_date"].lt("2023-08-28"), .001, .0005) if row["fee"] == "HISTORICAL_FEE_CORRECTED" else .0005
                if not np.allclose(taxes["stamp_tax"], sell * rule, atol=1e-7, rtol=0):
                    raise AssertionError(f"sell stamp tax mismatch in {run}")
        scenario = pd.read_csv(folder / "cost_attribution.csv")
        stress = scenario.loc[scenario["fee"].isin(["S1_BUY_PLUS_10BP", "S2_BUY_PLUS_20BP"])]
        if not stress["common_buys_with_higher_realized_slippage"].gt(0).all():
            raise AssertionError("engine did not realize a slippage stress on common buy fills")
        spa = json.loads((folder / "spa.json").read_text())
        if spa["n_alternatives"] != len(MAIN) - 1 or not np.isfinite(spa["observed_statistic"]):
            raise AssertionError("incomplete family-level SPA")
        decisions[stage] = {"formal_books": len(actual), "main_books": len(required),
                            "spa_alternatives": spa["n_alternatives"], "matched_fits": True}
    outputs = pd.DataFrame(books)
    outputs.to_csv(root / "audit" / "private_ledger_manifest.csv", index=False)
    registration_path = root / "audit" / "preregistration.json"
    registration = json.loads(registration_path.read_text())
    registered_hash = registration.pop("preregistration_sha256")
    if digest(registration) != registered_hash:
        raise AssertionError("preregistration verification failed")
    gate = registration["economic_gate"]
    gate_keys = ("id", "delta_cagr_min_abs", "delta_sharpe_min", "nav_rel_min", "maxdd_worse_max_abs", "nav_abs_min")
    write_json(root / "audit" / "verification.json", {
        "status": "COMPLETE", "main_models": len(core), "trained_models_total": len(fitting),
        "formal_books": sum(stage["formal_books"] for stage in decisions.values()),
        "ledger_files_hashed": len(outputs), "same_fit_and_forecast_masks": True, "label_cutoffs_checked": True,
        "frozen_registration_sha256": registered_hash,
        "canonical_economic_threshold_sha256": digest({k: gate[k] for k in gate_keys}),
        "stages": decisions, "checks": ["asset identity", "terminal position value and date",
                                       "historical and constant sell tax", "realized stress cost", "family SPA"],
        "CURRENT_BASELINE_CHANGED": False, "PRODUCTION_CONFIG_CHANGED": False, "AUTO_PROMOTE": False,
    })
