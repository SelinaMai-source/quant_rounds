"""One locked replay. Historical yearly resets are read separately for reconciliation."""

from freeze import CODES, ENGINE, HERE, OLD, require, sha, verify
from preflight import CUT, START, n, native
import json
import pandas as pd
from pathlib import Path
from contextlib import redirect_stdout

BOOKS = HERE / "private"
FEES = ("S0", "S1", "S2", "S3")


def run():
    protocol = verify()
    v = n.read(HERE / "verification.json")
    require(
        v["protocol_sha256"]
        == sha(HERE / "locked.json")
        == "aa9929af40ce3d31114bf825e170a6f9ce4313ca457854a2d9064c8e50431db6",
        "freeze",
    )
    require(n.CANDIDATE_CODE == protocol["reference"] and n.CUT == CUT, "wrong account")
    require(
        Path(n.accounts.native.__file__).resolve().is_relative_to((ENGINE / "src").resolve())
        and v["verified_engine"] == n._source_hash(n.accounts.native.__file__),
        "engine mismatch",
    )
    require(
        all(
            v[k]
            for k in (
                "match_original_five",
                "match_original_ten",
                "match_rebuilt_five",
                "match_archived_plans",
            )
        ),
        "authentication",
    )
    require(
        n.FEES
        == dict(
            S0="S0_R7_ORIGINAL",
            S1="S1_BUY_PLUS_10BP",
            S2="S2_BUY_PLUS_20BP",
            S3="S3_HISTORICAL_STAMP_TAX",
        ),
        "fees",
    )
    plans = {}
    for code in CODES:
        f = OLD / "private/plans" / (code + ".parquet")
        n.verify_hash(f, protocol["plans"][code])
        plans[code] = pd.read_parquet(
            f, filters=[("signal_date", ">=", START), ("signal_date", "<", CUT)]
        )
    market = n._market(n.read(OLD / "frozen_manifest.json")["version"])
    require(market.calendar[-1] == CUT, "wrong cutoff")
    BOOKS.mkdir(mode=0o700, exist_ok=True)
    rows = []
    for fee in FEES:
        for code in CODES:
            key = BOOKS / f"{fee}_{code}"
            if not key.exists():
                key.mkdir(mode=0o700)
                with (key / "execution.log").open("x") as out, redirect_stdout(out):
                    d, t, m = native.book(plans[code], market, 2024, 2026, fee=fee, cut=CUT)
                d.to_parquet(key / "daily.parquet", index=False)
                t.to_parquet(key / "closed.parquet", index=False)
                row = dict(
                    code=code,
                    fee=fee,
                    protocol_sha=sha(HERE / "locked.json"),
                    daily=sha(key / "daily.parquet"),
                    closed=sha(key / "closed.parquet"),
                    terminal=m["terminal_positions"],
                )
                (key / "receipt.json").write_text(json.dumps(row, default=str))
            row = n.read(key / "receipt.json")
            require(
                row["code"] == code
                and row["fee"] == fee
                and row["protocol_sha"] == sha(HERE / "locked.json")
                and row["daily"] == sha(key / "daily.parquet")
                and row["closed"] == sha(key / "closed.parquet"),
                "immutable ledger",
            )
            rows.append(row)
            print("verified account", fee, code, flush=True)
    (HERE / "receipts.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    run()
