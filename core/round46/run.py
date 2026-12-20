"""Run exactly one block of the registered ledger schedule."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

from core.round44 import native as n
from core.round44.native import require
from core.round45 import accounts

from . import protocol as p
from . import signals


def run_books(plans, group, workers):
    design = n.read(p.LOCK)
    require(
        p.sha(p.REG) == design["registry_sha256"]
        and p.REG.read_bytes() == p.registry().to_csv(index=False).encode(),
        "Unregistered experiment",
    )
    tasks = accounts._tasks(plans, list(p.tasks(group)), workers)
    require(
        set(plans) == {t[2] for t in tasks} and design["accounts"] == len(list(p.tasks())),
        "Unexpected plans or tasks",
    )
    version = n._check_sources()
    require(version == design["data_version"], "Different native data")
    domain = accounts._domain(p.LOCK, version)
    market = n._market(version)
    sessions = market.calendar
    calendars = {
        stage: sessions[(sessions >= start) & (sessions <= end)]
        for stage, (start, end) in n.STAGES.items()
    }
    checked = {c: accounts._plan(df, sessions) for c, df in plans.items()}
    identities = {c: accounts._identity(df, c, domain, version) for c, df in checked.items()}
    target = p.WORK / "accounts"
    schedule = sorted(tasks, key=lambda t: -len(calendars[t[0]]))
    records = {}
    print("Native schedule", group, len(schedule), flush=True)
    with ProcessPoolExecutor(
        workers,
        mp_context=get_context("fork"),
        initializer=n._init_worker,
        initargs=(market, target, domain, checked, identities),
    ) as pool:
        futures = {pool.submit(accounts._worker, t): t for t in schedule}
        for future in as_completed(futures):
            task = futures[future]
            records[task] = accounts._verify(
                task, future.result(), target, domain, identities[task[2]], calendars[task[0]]
            )
            if len(records) % 50 == 0 or len(records) == len(tasks):
                print("Verified", group, len(records), "/", len(tasks), flush=True)
    require(domain == accounts._domain(p.LOCK, version), "Execution inputs changed")
    pd.DataFrame([records[t] for t in tasks]).to_csv(
        p.OUT / f"{group}_receipts.csv", index=False
    )


def execute(group, folder, workers):
    raw = p.freeze(folder)
    run_books(signals.build(raw, group, workers), group, workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=list(p.GROUPS))
    parser.add_argument("--external-factor-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    execute(args.group, args.external_factor_dir, args.workers)
