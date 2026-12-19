"""Execute registered schedules in isolated batches. No selection between batches."""

import argparse
from pathlib import Path

import pandas as pd

from core.round44.native import require

from . import accounts, signals
from . import protocol as p


def execute(group, folder, workers):
    raw = p.freeze(folder)
    plans = signals.build(raw, workers, group)
    expected = set(p.registry().code)
    hf = {c for c in expected if c.startswith("R45_HF_")}
    require(set(plans) == (hf if group == "hf" else expected - hf), "Incomplete plans")
    tasks = [t for t in p.tasks() if t[2] in plans]
    print("Native replay", group, len(tasks), flush=True)
    records = accounts.run(plans, tasks, workers)
    pd.DataFrame(records).to_csv(p.OUT / f"{group}_receipts.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=["residual", "hf"])
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--external-factor-dir", required=True, type=Path)
    args = parser.parse_args()
    execute(args.group, args.external_factor_dir, args.workers)
