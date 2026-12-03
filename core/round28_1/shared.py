"""Common native-book persistence and audited reuse for Rounds 28.1 and 29."""

import json
from pathlib import Path
import subprocess
import time

import pandas as pd

from core.local_executor import round7_fixed_sleeve_config, run_local_fixed_sleeve_backtest
from core.round27.io import write_json, write_parquet
from core.round28.backtest import account_metrics, orders, plan_frame
from core.round28.contract import COSTS, REPO, STAGES, digest
from core.stock_readonly import sha256_file

from .contract import BASE


def verify_round28(project, out):
    old = project / "result/round28"
    tracked = REPO / "result/round28"
    match = {}
    for name in ("run_record.json", "data_manifest.json", "preregistration.json", "model_hashes.csv",
                 "private_ledger_manifest.csv", "verification.json"):
        a, b = old / "audit" / name, tracked / "audit" / name
        a_hash = sha256_file(a)
        if a_hash != sha256_file(b):
            raise ValueError(f"private and committed Round28 metadata differ: {name}")
        match[name] = a_hash
    run = json.loads((old / "audit/run_record.json").read_text())
    source = {"engine_sha256": "src/first_board_hermes/fixed_sleeve_backtest.py",
              "ranker_factory_sha256": "src/first_board_hermes/baseline.py",
              "portfolio_driver_sha256": "core/round28/backtest.py",
              "factor_implementation_sha256": "core/round28/factors.py",
              "input_implementation_sha256": "core/round28/data.py"}
    import hashlib
    for field, path in source.items():
        blob = subprocess.check_output(["git", "-C", str(REPO), "show", f"{BASE}:{path}"])
        if hashlib.sha256(blob).hexdigest() != run[field]:
            raise ValueError(f"Round28 executed source does not match audited base: {path}")
    ledgers = pd.read_csv(old / "audit/private_ledger_manifest.csv")
    for row in ledgers.itertuples(index=False):
        if sha256_file(old / row.server_relative_path) != row.sha256:
            raise ValueError(f"Round28 private book changed: {row.server_relative_path}")
    fits = pd.read_csv(old / "audit/model_hashes.csv")
    for row in fits.itertuples(index=False):
        directory = old / "private/models" / row.cache_id
        model = directory / "models" / f"xgbranker_{row.year-3}_{row.year-1}_to_{row.year}.json"
        if sha256_file(directory / "predictions.parquet") != row.prediction_sha256 or sha256_file(model) != row.model_sha256:
            raise RuntimeError(f"Round28 materialized fit changed: {row.cache_id}")
    prereg = json.loads((old / "audit/preregistration.json").read_text())
    sha = prereg.pop("preregistration_sha256")
    if digest(prereg) != sha:
        raise RuntimeError("Round28 preregistration invalid")
    engine_data = old / "data/market.parquet"
    expected = set()
    for stage in STAGES:
        for book in json.loads((old / stage / "book_index.json").read_text()):
            expected.add((stage, book["fee"], book["experiment"]))
    write_json(out / "round28_reuse.json", {
        "status": "VERIFIED", "source_commit": BASE, "reuse": {"models": len(fits), "books": len(expected), "private_files": len(ledgers)},
        "frozen_metadata_sha256": match, "round28_data_version": run["data_version"],
        "market_sha256": sha256_file(engine_data), "round28_executed_sources_verified": source,
    })
    return old


def account(root, market, stage, fee, experiment, scores, comparator, *, trace=False, fractions=None, resume=False):
    from first_board_hermes import fixed_sleeve_backtest as official

    start, end = STAGES[stage]
    days = market.calendar
    days = days[(days >= start) & (days <= end)]
    scores = scores.loc[scores["signal_date"].between(start, end)].reset_index(drop=True)
    folder = root / stage / "books" / fee / experiment
    meta = folder / "summary.json"
    book_key = digest([stage, fee, experiment, trace, sorted(fractions.items()) if fractions is not None else None,
                       sha256_file(root / "audit/preregistration.json"),
                       sha256_file(Path(official.__file__)),
                       sha256_file(Path(__file__)),
                       pd.util.hash_pandas_object(scores, index=False).to_list()])
    if resume and meta.exists():
        old = json.loads(meta.read_text())
        if old["book_key"] == book_key and all(sha256_file(folder / f) == r["sha256"] for f, r in old["books"].items()
                                               if (folder / f).exists()) and all((folder / f).exists() for f in old["books"]):
            return old
    clock = time.monotonic()
    args = {**COSTS[fee], "allow_terminal_open": True}
    if trace:
        args["trace_sizing"] = True
    if fractions is not None:
        args["sizing_fractions"] = fractions
    result = run_local_fixed_sleeve_backtest(scores, market, start_date=start, end_date=end,
                                            config=round7_fixed_sleeve_config(), validation_hooks=args)
    trades, positions = result["trades"], result["positions"]
    if trades.empty:
        trades = trades.reindex(columns=["net_pnl"])
    else:
        trades["net_pnl"] = trades["sell_proceeds"] - trades["buy_cost"] + trades["cash_dividend"]
    result["trades"] = trades
    terminal = positions.loc[positions["trade_date"].eq(days[-1])].copy() if not positions.empty else positions
    result["terminal"] = terminal.reindex(columns=list(dict.fromkeys([*terminal.columns, "unrealized_pnl"])))
    result["plans"] = plan_frame(scores)
    result["orders"] = orders(result, result["plans"], days)
    result["nav"], metrics = account_metrics(result, days)
    files = {}
    for name, data in result.items():
        if isinstance(data, pd.DataFrame):
            path = folder / f"{name}.parquet"
            write_parquet(path, data)
            files[path.name] = {"sha256": sha256_file(path), "rows": len(data), "bytes": path.stat().st_size}
    write_json(folder / "engine_report.json", result["report"])
    row = {**metrics, "stage": stage, "fee": fee, "experiment": experiment, "primary_comparator_id": comparator,
           "book_key": book_key, "books": files, "runtime_seconds": round(time.monotonic() - clock, 3)}
    write_json(meta, row)
    return row


def ledger_index(root, rows):
    items = [{"stage": row["stage"], "fee": row["fee"], "experiment": row["experiment"],
              "server_relative_path": str(Path(row["stage"]) / "books" / row["fee"] / row["experiment"] / name), **meta}
             for row in rows for name, meta in row["books"].items()]
    pd.DataFrame(items).to_csv(root / "audit/private_ledger_manifest.csv", index=False)
