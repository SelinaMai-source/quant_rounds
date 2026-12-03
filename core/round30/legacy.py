"""Re-fit and compare the original seed predictions, then replay the archived account."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import json

import numpy as np
import pandas as pd

from first_board_hermes.baseline import RankerConfig, rolling_train_predict
from first_board_hermes.fixed_sleeve_backtest import prepare_fixed_sleeve_market
from core.local_executor import baseline_fixed_sleeve_config, run_local_fixed_sleeve_backtest
from core.paths import FS00263_FEATURES
from core.round27.io import write_json, write_parquet
from core.round28.data import CORE_MARKET, dated, sources, table
from core.round7.train import ensemble_rank_pct
from core.stock_readonly import sha256_file

from .contract import BACKTEST, ENSEMBLE, OLD_SCORE_CUTOFF, OLD_MARKET_CUTOFF, OLD_START, SEED_ROOT, SEEDS, TRIAL, TARGET, MATURITY

K = ["signal_date", "instrument_id"]
DATE_KEYS = ["trade_date", "instrument_id"]


def read_archive(identity, kind, cols=None):
    fields = list(dict.fromkeys(DATE_KEYS + list(FS00263_FEATURES) + [TARGET, MATURITY] + (cols or [])))
    return pd.read_parquet(identity["panel_paths"][kind], columns=fields)


def archive_seed(task):
    seed, train, test, audit, cache = task
    conf = RankerConfig(**{**audit["model_params"], "random_state": seed})
    out = cache / f"seed{seed}"
    g, report = rolling_train_predict(train, test, out, features=FS00263_FEATURES,
                                       first_prediction_year=2018, last_prediction_year=2026,
                                       target=TARGET, label_end_column=MATURITY, config=conf)
    return seed, g, report


def ranks(a):
    f = a.sort_values(["signal_date", "score", "instrument_id"], ascending=[True, False, True], kind="stable").copy()
    f["rank"] = f.groupby("signal_date").cumcount() + 1
    return f


def compare_scores(actual, archive):
    paired = ranks(actual).merge(ranks(archive), on=K, how="outer", suffixes=("_regenerated", "_archive"), indicator=True)
    co = paired.loc[paired["_merge"].eq("both")]
    topnew = paired.loc[paired["rank_regenerated"].eq(1)].set_index("signal_date")["instrument_id"]
    topold = paired.loc[paired["rank_archive"].eq(1)].set_index("signal_date")["instrument_id"]
    keys = topnew.index.union(topold.index)
    return {"ref_rows": len(archive), "new_rows": len(actual), "common": len(co), "new_only": int(paired["_merge"].eq("left_only").sum()),
            "ref_only": int(paired["_merge"].eq("right_only").sum()), "changed_raw_scores": int(co["score_regenerated"].ne(co["score_archive"]).sum()),
            "changed_ranks": int(co["rank_regenerated"].ne(co["rank_archive"]).sum()), "top1_changed_days": int(topnew.reindex(keys).ne(topold.reindex(keys)).sum()),
            "max_score_abs": float((co["score_regenerated"]-co["score_archive"]).abs().max())}


def reproduce(project, root, identity, workers, resume):
    done = root / "audit/legacy_reproduction.json"
    if resume and done.exists():
        prev = json.loads(done.read_text())
        if prev["identity_sha256"] == identity["identity_sha256"]:
            return prev
    train = read_archive(identity, "training_panel")
    test = read_archive(identity, "candidate_panel")
    cache = root / "private/legacy_refit"
    jobs = [(s, train, test, identity, cache) for s in SEEDS]
    by_seed, audit, folds = [], [], []
    with ProcessPoolExecutor(max_workers=min(5, workers), mp_context=get_context("spawn")) as pool:
        for seed, f, meta in pool.map(archive_seed, jobs):
            archive = pd.read_parquet(SEED_ROOT / f"seed{seed}" / TRIAL / "predictions.parquet")
            row = compare_scores(f[K+["score"]], archive[K+["score"]])
            audit.append({"seed": seed, **row})
            archived = json.loads((SEED_ROOT / f"seed{seed}" / TRIAL / "training_report.json").read_text())
            for old, new in zip(archived["folds"], meta["folds"], strict=True):
                folds.append({"seed": seed, "year": new["predict_year"], "fit_rows_archived": old["train_rows"],
                              "fit_rows_rebuilt": new["train_rows"], "pred_rows_archived": old["candidate_rows_scored"],
                              "pred_rows_rebuilt": new["candidate_rows_scored"]})
            by_seed.append(f)
    pd.DataFrame(audit).to_csv(root / "audit/legacy_prediction_parity.csv", index=False)
    pd.DataFrame(folds).to_csv(root / "audit/legacy_fold_parity.csv", index=False)
    archive = pd.read_parquet(ENSEMBLE / "predictions.parquet", columns=K+["score"])
    ensemble = ensemble_rank_pct(by_seed)
    compare = compare_scores(ensemble, archive)
    old, _, _ = sources(project)
    bars = dated(table(old, "daily_raw", start=pd.Timestamp(OLD_START).date(), end=pd.Timestamp(OLD_MARKET_CUTOFF).date(),
                       fields=CORE_MARKET))
    prepared = prepare_fixed_sleeve_market(bars)
    cfg = baseline_fixed_sleeve_config()
    legacy_report = json.loads(BACKTEST.read_text())
    r = {}
    accounts = {}
    for name, prediction in {"archived_scores": archive, "rebuilt_scores": ensemble}.items():
        book = run_local_fixed_sleeve_backtest(prediction.loc[prediction["signal_date"].le(OLD_SCORE_CUTOFF)],
                                              prepared, config=cfg, start_date=OLD_START, end_date=OLD_MARKET_CUTOFF)
        for key, frame in book.items():
            if isinstance(frame, pd.DataFrame):
                write_parquet(root / "private/legacy_replay" / name / f"{key}.parquet", frame)
        m = book["report"]["metrics"]
        expected = legacy_report["metrics"]
        r[name] = {"trades": m["completed_trades"], "trade_delta_archive": m["completed_trades"]-expected["completed_trades"],
                   "terminal_nav": m["final_asset"], "nav_delta_archive_cny": m["final_asset"]-expected["final_asset"],
                   "max_dd": m["max_drawdown"], "dd_delta_archive": m["max_drawdown"]-expected["max_drawdown"],
                   "market_gate_rejections": m["market_gate_rejected_signals"], "open_gap_rejections": m["open_gap_rejections"]}
        accounts[name] = book
    pa, pb = (accounts[name] for name in ("archived_scores", "rebuilt_scores"))
    visible_a = pa["trades"][["signal_date", "instrument_id", "entry_date", "actual_exit_date", "initial_quantity"]]
    visible_b = pb["trades"][list(visible_a.columns)]
    variant = visible_a.merge(visible_b, on=list(visible_a.columns), how="outer", indicator=True)
    actual_archive_status = abs(r["archived_scores"]["nav_delta_archive_cny"]) < 1e-6 and r["archived_scores"]["trade_delta_archive"] == 0
    score_same = compare["changed_ranks"] == compare["new_only"] == compare["ref_only"] == 0
    op = {"status": "ARCHIVE_REPLAY_MATCH" if actual_archive_status and score_same else "REBUILT_REFERENCE",
          "identity_sha256": identity["identity_sha256"], "window": [OLD_START, OLD_SCORE_CUTOFF, OLD_MARKET_CUTOFF],
          "archive_ledgers": "Only original report retained at authoritative run path; archived-score replay supplies comparable daily/lot files",
          "archive_reference": {k: legacy_report["metrics"][k] for k in ("final_asset","annualized_return","sharpe_zero_rate","max_drawdown","completed_trades")},
          "ensemble": compare, "replay": r, "nav_max_abs_between_replays": float((pa["nav"]["total_asset"]-pb["nav"]["total_asset"]).abs().max()),
          "archived_replay_only_trade_events": int(variant["_merge"].eq("left_only").sum()),
          "rebuilt_replay_only_trade_events": int(variant["_merge"].eq("right_only").sum()),
          "rebuild_environment": identity["xgboost"], "seed_model_artifacts": []}
    for file in sorted(cache.glob("seed*/models/*.json")):
        op["seed_model_artifacts"].append({"file": str(file.relative_to(root)), "sha256": sha256_file(file)})
    write_json(done, op)
    return op
