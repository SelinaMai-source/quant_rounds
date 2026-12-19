"""Unseal historical sleeve inputs only after the independent development rule passes."""

from __future__ import annotations

import argparse
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from core.round40.contract import ARCHIVE, ROOT, SCENARIOS, digest, read, require, save

from . import acceptance, sleeves
from .registry import A1, A2, B1, B2, OUT, PRIVATE, REF, SCENES, SPEC, verify

LOCK = OUT / "development_lock.json"


def ledger_check(area, audit):
    for c, book in audit.items():
        require(book["code"] == c and set(book["scenarios"]) == set(SCENES), "Ledger scenarios")
        for s, d in book["scenarios"].items():
            for k in ("nav", "trades"):
                path = area / "private/accounts" / c / s / (k + ".parquet")
                require(digest(path) == d[k + "_sha256"], "Ledger changed")


def locked():
    verify()
    gate = read(OUT / "independent_gate.json")
    ruled = read(OUT / "opening_native.json")
    first = read(OUT / "auction_gate.json")
    require(
        gate["registered"] == ruled["registered"] == digest(SPEC)
        and first[A2]["status"] == "STOPPED_AT_DEV"
        and not ruled["accounts"][A1]["eligible"],
        "Unregistered release",
    )
    for c, d in ruled["accounts"].items():
        for kind in ("nav", "trades", "orders"):
            require(
                digest(PRIVATE / "dev/private/accounts" / c / "S0" / (kind + ".parquet"))
                == d[kind + "_sha256"],
                "Development account drift",
            )
    eligible = []
    ledger_check(PRIVATE / "dev", {c: read(OUT / f"dev_{c}_receipt.json") for c in [B1, B2]})
    for c in (B1, B2):
        nav = pd.read_parquet(PRIVATE / "dev/private/accounts" / c / "S0/nav.parquet")
        require(nav.trade_date.max() == pd.Timestamp("2023-12-29"), "Development end")
        daily = nav.total_asset.pct_change(fill_method=None).iloc[1:]
        if sleeves.passes(
            252**0.5 * daily.mean() / daily.std(),
            nav.total_asset.iat[-1] - nav.total_asset.iat[0],
        ):
            eligible.append(c)
    require(
        eligible == gate["eligible"]
        and gate["mix_source"] == (eligible[0] if eligible else None),
        "Admission mismatch",
    )
    paths = [
        "independent_gate.json",
        "auction_gate.json",
        "opening_native.json",
        "auction_decision_tails.csv",
        "auction_decision_quintiles.csv",
        *gate["evidence"],
    ]
    inputs = {name: digest(OUT / name) for name in paths}
    entry = {
        "spec": digest(SPEC),
        "inputs": inputs,
        "eligible": eligible,
        "mix_source": gate["mix_source"],
        "code": {
            k: digest(ROOT / "core/round43" / k)
            for k in ["auction.py", "buffer.py", "hedge.py", "acceptance.py"]
        },
    }
    if not LOCK.exists():
        require(not (PRIVATE / "full").exists(), "Late release")
        save(LOCK, {**entry, "utc": datetime.now(UTC).isoformat()})
    prior = read(LOCK)
    require(all(prior[k] == v for k, v in entry.items()), "Gate drift")
    return eligible


def reference(area):
    # The same immutable R7 S0-S5 ledgers used and reconciled last round.
    receipt = ROOT / "result/round42/native_receipts.json"
    require(
        read(ROOT / "result/round42/decision.json")["audit_sha256"][receipt.name]
        == digest(receipt),
        "Receipt mismatch",
    )
    folder = (
        ROOT.parent / "round42_r7_v1_full_market_alpha/result/round42/private/accounts" / REF
    )
    records = {r["scenario"]: r for r in read(receipt) if r["code"] == REF}
    require(set(records) == set(SCENARIOS), "R7 stress missing")
    for s, r in records.items():
        require(
            r["sell_tax_bps"] == 5
            and r["accounting_verified"]
            and r["extra_buy_bps"] == {"S1": 10, "S2": 20}.get(s, 0),
            "Reference contract",
        )
        target = area / "private/accounts" / REF / s
        target.mkdir(parents=True, exist_ok=True)
        for name in ("nav", "trades"):
            before = folder / s / (name + ".parquet")
            store = target / before.name
            require(digest(before) == r[name + "_sha256"], "Reference changed")
            shutil.copyfile(before, store)
            require(digest(store) == r[name + "_sha256"], "Copy failed")
            if s == "S0":
                data = pd.read_parquet(store)
                pd.testing.assert_frame_equal(
                    data,
                    pd.read_parquet(ARCHIVE / store.name, columns=list(data)),
                    check_exact=True,
                    check_dtype=False,
                )
    save(OUT / "reference_receipts.json", records)


def run(directory):
    eligible = locked()
    require(eligible, "C_BLOCKED")
    area = sleeves.run(directory, full=True)
    require(eligible == locked(), "Lock drift")
    reference(area)
    ledger_check(area, {c: read(OUT / f"full_{c}_receipt.json") for c in eligible})
    result = acceptance.run(area, eligible)
    for name in [*result["tables_sha256"], "acceptance_summary.json"]:
        require(Path(name).name == name and name.startswith("acceptance_"), "Bad table")
        shutil.copyfile(area / name, OUT / name)
    print(result["decision"], result["selected"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--external-factor-dir", type=Path, required=True)
    run(p.parse_args().external_factor_dir)
