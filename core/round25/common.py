"""Run identity, isolated work area and locked observations."""

import json
from hashlib import sha256
from pathlib import Path

import pandas as pd

from core.paths import RESULT_ROOT
from core.round7.contract import FIVE_HEAD, TEN_HEAD

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "result/round25"
PRIV = ROOT / ".private"
PRIV.mkdir(exist_ok=True, mode=0o700)
DATA = RESULT_ROOT / "round22_3/data"
E0 = RESULT_ROOT / "round22_3/candidates/R223_E0"
KEY = ["trade_date", "instrument_id"]
SIG = ["signal_date", "instrument_id"]
CUT = pd.Timestamp("2023-12-31")
HEADS = [FIVE_HEAD, TEN_HEAD]
MAN = json.loads((OUT / "frozen_manifest.json").read_text())


def dump(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=str) + "\n"
    )


def fingerprint(path):
    with open(path, "rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def frozen():
    return (
        pd.read_parquet(E0 / "predictions.parquet")
        .rename(columns={"signal_date": "trade_date", "score": "base"})
        .set_index(KEY)
        .sort_index()
    )


def validate_screen():
    """Require the immutable selection and the exact per-key audit before opening accounts."""
    if (
        fingerprint(OUT / "frozen_manifest.json")
        != "7f76a028951ba135d41a5dc932f3787a581cf8309f464c7cb822e6ebdf417e93"
    ):
        raise ValueError("Preregistration changed")
    screen = json.loads((OUT / "external_screen.json").read_text())
    path = OUT / "external_gate.csv"
    if screen["cutoff"] != str(CUT.date()) or fingerprint(path) != screen["screen_sha256"]:
        raise ValueError("Selection information changed")
    audit = pd.read_csv(path, dtype={"factor_id": str})
    groups = MAN["external_gate"]["groups"]
    if (
        audit.factor_id.duplicated().any()
        or not audit.group.isin(groups).all()
        or not audit.status.isin(["PASS", "FAIL"]).all()
    ):
        raise ValueError("Unexpected screen evidence")
    for g in groups:
        rows = audit[audit.group == g]
        if (
            set(rows.factor_id) != set(screen["value_sha256"][g])
            or screen["passed"][g] != list(rows[rows.status == "PASS"].factor_id)
            or type(screen["counts"][g]) is not int
            or screen["counts"][g] < len(rows)
        ):
            raise ValueError("Bad discovery counts or selected identifiers")
    return screen


def check_composite():
    screen = validate_screen()
    if not any(screen["passed"].values()):
        raise RuntimeError("External study blocked by its preregistered screen")
    audit = json.loads((OUT / "composite_audit.json").read_text())
    if (
        audit["sha256"] != fingerprint(PRIV / "composite.parquet")
        or audit["screen_sha256"] != screen["screen_sha256"]
    ):
        raise ValueError("Unknown composite")
