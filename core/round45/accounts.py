"""Batch native ledger runner. Caller supplies fully risk-sized candidate plans.

Only the worker processes bind the historical engine's globals. The market is
prepared once per data vintage, then shared copy-on-write. Each cash account
has its own digest, independent of task ordering, chunking and parallelism.
"""

from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from io import StringIO
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from core.round27.io import write_parquet
from core.round28.train import frame_digest
from core.round30_r7_v1 import accounts as engine
from core.round30_r7_v1.baseline import order, read
from core.round30_r7_v1.contract import COSTS, digest
from core.round44 import native as prior
from core.round44.native import CUT, FEES, REF, SIG, STAGES, START, require

OUT = Path(__file__).resolve().parents[2] / "result/round45"
COLS = [*SIG, "score", "allocation_multiplier"]


def _tasks(plans, tasks, workers):
    require(type(workers) is int and workers > 0, "Positive integral worker count required")
    tasks = [tuple(t) for t in tasks]
    require(len(tasks) == len(set(tasks)), "Duplicate account task")
    for stage, fee, code in tasks:
        require(stage in STAGES and fee in FEES, "Unregistered stage or fee")
        require(
            isinstance(code, str)
            and re.fullmatch(r"[A-Za-z0-9_]{1,128}", code)
            and code in plans,
            "Unsafe or missing account code",
        )
    return tasks


def _plan(frame, sessions):
    require(
        frame.columns.is_unique and set(frame.columns) == set(COLS) and not frame.empty,
        "Expected nonempty four-column risk-sized signal frame",
    )
    dates = frame.signal_date
    require(
        dates.isin(sessions).all() and dates.ge(START).all() and dates.lt(CUT).all(),
        "Signal outside executable calendar",
    )
    require(
        pd.api.types.is_string_dtype(frame.instrument_id)
        and not frame[COLS].isna().any().any()
        and not frame.duplicated(SIG).any()
        and np.isfinite(frame.score.to_numpy(dtype=float)).all(),
        "Invalid or duplicate signal",
    )
    require(
        frame.allocation_multiplier.isin(prior.risk.VALID_MULTIPLIERS).all()
        and frame.groupby("signal_date").allocation_multiplier.nunique().eq(1).all(),
        "Invalid or inconsistent daily allocation",
    )
    # The plan audit and the native matcher must see the same first two rows.
    return order(frame[COLS])


def _domain(frozen, version):
    hashes = [
        prior._source_hash(path)
        for path in (
            frozen,
            __file__,
            prior.__file__,
            engine.__file__,
            engine.native.__file__,
            prior.local_executor.__file__,
            prior.backtest.__file__,
            prior.baseline.__file__,
            prior.risk.__file__,
        )
    ]
    return digest(
        [
            hashes,
            version,
            STAGES,
            FEES,
            COSTS,
            str(CUT.date()),
            REF,
            pd.__version__,
            np.__version__,
        ]
    )


def _identity(frame, code, domain, version):
    risk = frame[["signal_date", "allocation_multiplier"]].drop_duplicates("signal_date")
    signals = frame_digest(frame)
    return {
        "data_version": version,
        "signal_sha256": signals,
        "risk_state_sha256": frame_digest(risk),
        "model_identity": digest([domain, code, signals]),
    }


def _worker(task):
    stage, fee, code = task
    # Keep hundreds of unverified intermediate account values out of the log.
    with redirect_stdout(StringIO()):
        receipt, _ = engine._book((stage, FEES[fee], code), baseline=REF)
    return receipt


def _verify(task, receipt, target, domain, identity, calendar):
    stage, fee, code = task
    require(
        all(receipt.get(key) == value for key, value in identity.items())
        and receipt["primary_comparator_id"] == REF,
        "Account binding mismatch",
    )
    folder = prior._ledger_folder(target, task)
    summary = folder / "summary.json"
    require(read(summary) == receipt, "Ledger receipt changed during replay")
    daily = prior._read_verified(target, task, receipt)
    require(
        pd.DatetimeIndex(daily.trade_date).equals(calendar), "Incomplete valuation calendar"
    )
    if code == REF and stage in ("stage1", "stage2"):
        prior._verify_original(task, target)
    destination = target / "daily" / stage / fee / f"{code}.parquet"
    write_parquet(destination, daily)
    return {
        "stage": stage,
        "fee": fee,
        "code": code,
        "book": receipt["book_key"],
        "domain": domain,
        "signal_sha256": identity["signal_sha256"],
        "risk_sha256": identity["risk_state_sha256"],
        "summary_sha256": prior._source_hash(summary),
        "daily_sha256": prior._source_hash(destination),
    }


def run(plans, tasks, workers):
    """Return verified compact receipts in caller order, including cached accounts."""
    frozen = OUT / "frozen_manifest.json"
    require(frozen.is_file() and read(frozen), "Freeze the experiment before execution")
    tasks = _tasks(plans, tasks, workers)
    if not tasks:
        return []
    version = prior._check_sources()
    domain = _domain(frozen, version)
    market = prior._market(version)
    sessions = market.calendar
    calendars = {
        stage: sessions[(sessions >= start) & (sessions <= end)]
        for stage, (start, end) in STAGES.items()
    }
    codes = sorted({code for _, _, code in tasks})
    signals = {code: _plan(plans[code], sessions) for code in codes}
    if REF in signals:
        old = pd.read_parquet(
            prior.SOURCE / f"private/strategies/{prior.PRIOR}/signals.parquet",
            columns=COLS,
            filters=[("signal_date", "<", CUT)],
        )
        prior._same(signals[REF], order(old))
    identities = {code: _identity(signals[code], code, domain, version) for code in codes}
    target = OUT / "private/accounts"
    # Long phase books go first. Each completed ledger is checked while the
    # remaining tasks are executing, and verified fresh on every cache hit.
    schedule = sorted(tasks, key=lambda t: -len(calendars[t[0]]))
    records = {}
    with ProcessPoolExecutor(
        min(workers, len(tasks)),
        mp_context=get_context("fork"),
        initializer=prior._init_worker,
        initargs=(market, target, domain, signals, identities),
    ) as pool:
        futures = {pool.submit(_worker, task): task for task in schedule}
        for future in as_completed(futures):
            task = futures[future]
            records[task] = _verify(
                task, future.result(), target, domain, identities[task[2]], calendars[task[0]]
            )
            if len(records) % 50 == 0 or len(records) == len(tasks):
                print(f"Verified native accounts {len(records)}/{len(tasks)}", flush=True)
    require(domain == _domain(frozen, version), "Execution inputs changed during replay")
    return [records[t] for t in tasks]
