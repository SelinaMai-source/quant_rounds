#!/usr/bin/env python3
"""Acquire, prepare, replay, and verify the six frozen Round 27 strategies."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from core.round27.io import ROOT, START, IncompleteInputs, write_json, write_parquet


def acquire(inputs):
    from core.round27.amazing import acquire_amazing, acquire_minutes
    from core.round27.hermes import DATED_TABLES, REFERENCE_TABLES, close_limit_selection, read_archive, supplement

    supplements = supplement(inputs / "hermes_supplement")
    print(f"Hermes 补充表 {supplements['status']}", flush=True)
    amazing_root = inputs / "amazingdata"
    amazing_marker = amazing_root / "manifest.json"
    amazing = json.loads(amazing_marker.read_text()) if amazing_marker.is_file() else {}
    if amazing.get("status") != "COMPLETE":
        amazing = acquire_amazing(amazing_root)
    if not (amazing_root / "calendar.parquet").is_file():
        raise IncompleteInputs("AmazingData 交易日历未获取")

    archive_root = inputs / "hermes_archive"
    archive_marker = archive_root / "manifest.json"
    archive = json.loads(archive_marker.read_text()) if archive_marker.is_file() else {}
    tables = {entry["path"] for entry in archive.get("files", [])}
    if archive.get("status") != "COMPLETE" or tables != {f"{name}.parquet" for name in DATED_TABLES + REFERENCE_TABLES}:
        archive = read_archive(archive_root, pd.read_parquet(amazing_root / "calendar.parquet"))
    selection = close_limit_selection(archive_root)
    write_parquet(archive_root / "close_limit_selection.parquet", selection)
    minute_root = inputs / "minutes"
    minute_marker = minute_root / "manifest.json"
    minutes = json.loads(minute_marker.read_text()) if minute_marker.is_file() else {}
    if minutes.get("status") != "COMPLETE":
        minutes = acquire_minutes(selection, minute_root)
    statuses = {"hermes_archive": archive["status"], "hermes_supplement": supplements["status"],
                "amazingdata_options": amazing["status"], "amazingdata_minutes": minutes["status"]}
    write_json(ROOT / "acquisition_status.json", statuses)
    print(json.dumps(statuses, ensure_ascii=False), flush=True)
    return statuses


def prepare(inputs, prepared, snapshot_path):
    from core.round27.archive_snapshot import normalize_archive
    from core.round27.features import prepare_equity
    from core.round27.options import prepare_options

    options = prepare_options(inputs / "amazingdata", prepared)
    print(f"PUT_SKEW25 {options['status']}，{options['valid_iv_rows']} 行有效 IV", flush=True)
    if options["status"] != "COMPLETE":
        raise IncompleteInputs(f"PUT_SKEW25 覆盖不足：{options['missing_forward_sessions']}")
    if snapshot_path is None:
        snapshot = normalize_archive(inputs)
    else:
        from zyquant.data import DataSnapshot

        snapshot = DataSnapshot(snapshot_path, verify_hashes=True)
    equity = prepare_equity(snapshot, inputs, prepared)
    write_json(prepared / "manifest.json", {"status": "COMPLETE", "snapshot_fingerprint": equity["snapshot_fingerprint"],
                                           "files": [*equity["files"], options["file"]]})


def main():
    from core.round27.replay import YEAR_START, replay, run_historical_parity, verify

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "acquire", "prepare", "parity", "replay", "verify", "publish"), default="all")
    parser.add_argument("--snapshot", type=Path, help="Use an existing canonical Hermes snapshot for the extension")
    parser.add_argument("--hermes-env", type=Path, help="Load the server's authorized Hermes connection settings")
    parser.add_argument("--start-date", type=date.fromisoformat, choices=(START, YEAR_START), default=START,
                        help="Evaluation window start for replay and verify")
    args = parser.parse_args()
    if args.start_date != START and args.stage not in {"all", "replay", "verify"}:
        parser.error("--start-date applies to all, replay, and verify")
    if args.hermes_env is not None:
        for raw_line in args.hermes_env.read_text(encoding="utf-8").splitlines():
            key, equals, value = raw_line.removeprefix("export ").partition("=")
            key = key.strip()
            if equals and key.startswith(("HERMES_MYSQL_", "HERMES_CLICKHOUSE_")):
                os.environ.setdefault(key, value.strip().strip("'\""))
    inputs, prepared = ROOT / "inputs", ROOT / "prepared"
    ROOT.mkdir(parents=True, exist_ok=True)

    with (ROOT / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "Round 27 已有运行中的进程\n")
        try:
            if args.stage in {"all", "acquire"}:
                statuses = acquire(inputs)
                if args.stage == "acquire" and "BLOCKED" in statuses.values():
                    raise IncompleteInputs("Hermes PCV、BCVP_15MIN 和封单事件需要只读查询权限")
            if args.stage in {"all", "parity"}:
                run_historical_parity()
            if args.stage in {"all", "prepare"}:
                prepare(inputs, prepared, args.snapshot)
            if args.stage in {"all", "replay"}:
                replay(prepared, start=args.start_date)
            if args.stage == "verify":
                verify(prepared, start=args.start_date)
            if args.stage == "publish":
                from core.round27.publish import publish

                publish()
        except FileNotFoundError as exc:
            print(f"Round 27 缺少输入文件  {exc.filename or exc}", file=sys.stderr)
            return 2
        except IncompleteInputs as exc:
            print(f"Round 27 待补数据  {exc}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
