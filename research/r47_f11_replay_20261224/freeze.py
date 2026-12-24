"""Register the existing candidate before running either historical book."""

import hashlib
import os
import json
from pathlib import Path
import csv

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parents[1]
ROOT = Path(os.environ.get("RESEARCH_DATA_ROOT", ENGINE.parents[1])).resolve()
OLD = Path(
    os.environ.get("ROUND47_OUTPUT", ROOT / "new_rounds/round47/result/round47")
).resolve()
CODES = ("R7_REF", "F11_rawF_open")
HEADS = ("five_full_orig", "five_g1_ret_5_open", "ten_full_orig")


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def require(ok, what):
    if not ok:
        raise ValueError(what)


def registry():
    observed = json.loads((OLD / "frozen_manifest.json").read_text())
    specs = [r for r in observed["plans"] if r["code"] in CODES]
    require([r["code"] for r in specs] == list(CODES), "candidate identity")
    require(
        specs[1]["five"] == "g1_ret_5"
        and specs[1]["five_add"] == "open"
        and specs[1]["ten"] == "full"
        and not specs[1]["ten_add"],
        "substitution",
    )
    plans = {}
    for path in sorted(OLD.glob("plans_*.csv")):
        with path.open() as stream:
            for r in csv.DictReader(stream):
                if r["code"] in CODES:
                    require(r["code"] not in plans, "non-unique")
                    plans[r["code"]] = r["sha"]
    require(set(plans) == set(CODES), "plans")
    signatures = {}
    for name in HEADS:
        meta = json.loads((OLD / "private/scores" / f"{name}.json").read_text())
        signatures[name] = meta["score_sha"]
    return dict(
        reference="R7_FS01122_DUAL90_10_CLEAN",
        source="6e91d15",
        engine="8269e4e",
        source_sha256=sha(OLD / "frozen_manifest.json"),
        plans=plans,
        scores=signatures,
        models=specs,
        period=["2024-01-01", "2026-07-24"],
        window="previously inspected by original selection",
        book="start flat at 300000, no prior order, continuous across year-end, mark open holdings at cutoff",
        model="fixed annual three-year trailing fits, labels mature before scoring year; no retrospective tuning",
        allocation="Ten 90%, Five 10%, frozen original risk thresholds, top two",
        primary="S0 ROUND7_FLAT_5BP",
        sensitivity=["S1 buy +10bp", "S2 buy +20bp", "S3 historical stamp tax"],
        inference="Paired daily returns, circular 20 session blocks, 5000 draws, seed 44017. Descriptive only.",
        summaries=["2024-2026", "2024-2025", "2024", "2025", "2026 partial"],
        checks="Compare archived separate cash resets, same date/rank switches, contribution concentration, leave one year and two best days out. No candidate selection.",
        approved=list(CODES),
        forward_start_excluded="2026-07-25",
        AUTO_PROMOTE=False,
        PRODUCTION_CONFIG_CHANGED=False,
    )


def verify():
    r = registry()
    require(json.loads((HERE / "locked.json").read_text()) == r, "protocol drift")
    return r


if __name__ == "__main__":
    with (HERE / "locked.json").open("x") as out:
        json.dump(registry(), out, ensure_ascii=False, indent=2)
    print(sha(HERE / "locked.json"), verify()["plans"])
    (HERE / "locked.json").chmod(0o400)
