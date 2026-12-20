"""Tie every diagnostic to an executed, immutable, calendar-matched account."""

from pathlib import Path

import pandas as pd

from core.round44 import native as n
from core.round44.native import REF, require

from . import protocol as p


def reconcile(records):
    keys = list(records[["stage", "fee", "code"]].itertuples(index=False, name=None))
    require(
        len(set(keys)) == len(keys) and set(keys) == set(p.tasks()),
        "Book set differs from lock",
    )
    require(records.domain.nunique() == 1 and records.book.is_unique, "Book identity invalid")
    require(
        records.groupby("code")[["signal_sha256", "risk_sha256"]].nunique().eq(1).all().all(),
        "Changed signals across stress or resets",
    )
    table = records.drop_duplicates("code").set_index("code")
    require(
        table.loc[table.index.str.endswith("_FIX"), "risk_sha256"]
        .eq(table.at[REF, "risk_sha256"])
        .all(),
        "Fixed multiplier path changed",
    )
    for owner in p.NAMES:
        require(
            table.loc[[owner, *p.nulls(owner)], "signal_sha256"].is_unique, "Repeated shuffle"
        )
        require(
            table.at[owner + "_ALLNAN", "signal_sha256"] == table.at[REF, "signal_sha256"],
            "ALLNAN signals changed",
        )


def audit():
    lock = n.read(p.LOCK)
    require(
        p.sha(p.REG) == lock["registry_sha256"]
        and p.REG.read_bytes() == p.registry().to_csv(index=False).encode(),
        "Registry changed",
    )
    records = pd.concat([pd.read_csv(p.OUT / f"{group}_receipts.csv") for group in p.GROUPS])
    reconcile(records)
    root = p.WORK / "accounts"
    for r in records.itertuples():
        dir_ = n._ledger_folder(root, (r.stage, r.fee, r.code))
        require(
            p.sha(dir_ / "summary.json") == r.summary_sha256
            and p.sha(root / "daily" / r.stage / r.fee / (r.code + ".parquet"))
            == r.daily_sha256,
            "Daily or native receipt changed",
        )

    def daily(stage, code):
        return pd.read_parquet(root / "daily" / stage / "S0" / (code + ".parquet"))

    reference = pd.read_csv(n.REPO / "result/round45/residual_receipts.csv")
    old = reference[reference.code == REF].set_index(["stage", "fee"]).sort_index()
    new = records[records.code == REF].set_index(["stage", "fee"]).sort_index()
    fields = ["daily_sha256", "signal_sha256", "risk_sha256"]
    pd.testing.assert_frame_equal(old[fields], new[fields], check_exact=True)
    source_hashes = records.drop_duplicates("code").set_index("code").signal_sha256
    proof = {}
    for group, names in p.GROUPS.items():
        sig = n.read(p.WORK / f"{group}_checks.json")
        required = {
            z
            for name in names
            for z in [name, *p.nulls(name), name + "_FUTURE", name + "_ALLNAN"]
        }
        require(
            set(sig) == required
            and all(v["signals"]["complete"] == source_hashes.at[c] for c, v in sig.items()),
            "Signal hashes differ from native account inputs",
        )
        for name in names:
            actual = sig[name]
            future = sig[name + "_FUTURE"]
            require(
                all(v["prefix"] == future[k]["prefix"] for k, v in actual.items())
                and actual["signals"]["complete"] != future["signals"]["complete"],
                "Invalid future test",
            )
            for stage in ("stage1", "stage2"):
                n._same(daily(stage, REF), daily(stage, name + "_ALLNAN"))
            a, b = daily("stage1", name), daily("stage1", name + "_FUTURE")
            n._same(a[a.trade_date <= n.PREFIX], b[b.trade_date <= n.PREFIX])
            proof[name] = {
                "ALLNAN_exact_both": True,
                "future_prefix_signals_and_daily_exact": True,
                "prefix_days": int(a.trade_date.le(n.PREFIX).sum()),
                "suffix_changed": True,
                "distinct_nulls": len(p.nulls(name)),
                "fixed_multiplier_identity": True,
            }
    folds = n.read(p.OUT / "hf_folds.json")["S0"]
    require(
        [f["year"] for f in folds] == list(range(2018, 2027))
        and all(
            f["actual_features"] == [p.OPEN, p.EXT]
            and f["seeds"] == list(n.SEEDS)
            and f["max_label_maturity"] < str(f["year"]) + "-01-01"
            for f in folds
        ),
        "Training masks changed",
    )
    require(n._check_sources() == lock["data_version"], "Changed input archive")
    report = {
        "registered_books": len(records),
        "registry_sha256": p.sha(p.REG),
        "contract": p.sha(p.LOCK),
        "baseline_prior_accounts_exact": len(old),
        "controls": proof,
        "domain": records.domain.iloc[0],
        "checksums": {f.name: p.sha(f) for f in sorted(Path(__file__).parent.glob("*.py"))},
    }
    n.write_json(p.OUT / "verification.json", report)
    return report


if __name__ == "__main__":
    print(audit()["registered_books"], "verified native accounts")
