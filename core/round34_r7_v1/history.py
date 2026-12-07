"""Lineage and novelty evidence from the distinct archived research branches."""
import hashlib
import io
import re
import subprocess

import pandas as pd

from core.round27.io import write_json
from core.stock_readonly import sha256_file

BANNED = (
    "breadth, advancing count or limit-up count versus MA20",
    "auction gaps or simple auction breadth",
    "existing style or sector strength score",
    "single ranker score margin, confidence or percentile spread",
    "put-skew or IV shock",
    "old factor with a changed sign, scalar, monotonic transform or adjacent window",
)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def evidence(repo, project, dest):
    historical = project / "research/round33_r7_v1_publish"
    refs = {
        "30": "701f7b9d4aa4937dad692c5cedd1ef290a847316",
        "31": "b3b4a0db5a7712074c7ce0ed723c5b3b6a886af3",
        "32": "73781199085ecca5ed26fccaae4f78f74fda0e98",
        "33": "44a9c3b59fa57e01b8b918b3601613b6aade1e4b",
    }
    sources, entries = [], []
    for key in ("families", "registry", "lineage", "trial_registry", "rejected_archive"):
        file = project / f"research/factor_zoo/{key}.csv"
        table = pd.read_csv(file).fillna("")
        sources.append({"source": f"research/factor_zoo/{key}.csv", "sha256": sha256_file(file), "rows": len(table)})
        entries.extend({"source": f"factor_zoo/{key}", "id": item.get("factor_id", item.get("id", "")),
                        "formula": item.get("formula", ""), "family": item.get("family", ""),
                        "status": classification(item), "evidence": str(item.get("reason", item.get("promotion_reason", "")))}
                       for item in table.to_dict("records"))
    for number, commit in refs.items():
        paths = git(historical, "ls-tree", "-r", "--name-only", commit).decode().splitlines()
        for path in paths:
            if (path.startswith(f"core/round{number}_r7_v1/") and path.endswith(("contract.py", "factors.py"))) or (
                    path.startswith(f"result/round{number}_r7_v1/") and
                    path.endswith(("REPORT.md", "factor_decisions.csv", "novelty_audit.csv", "availability_policy.md"))):
                evidence = git(historical, "show", f"{commit}:{path}")
                sources.append({"source": path, "commit": commit, "sha256": hashlib.sha256(evidence).hexdigest()})
                if path.endswith(".csv"):
                    table = pd.read_csv(io.BytesIO(evidence)).fillna("")
                    entries.extend({"source": path, "commit": commit,
                                    "id": item.get("factor", item.get("experiment_id", item.get("experiment", ""))),
                                    "formula": item.get("formula", item.get("definition", "")),
                                    "family": item.get("family", item.get("prior", "")), "status": classification(item),
                                    "evidence": str(item.get("reason", item.get("decision", "")))}
                                   for item in table.to_dict("records"))
    for n in (2, 4, 7, 8, 9, 16):
        tracked = git(repo, "ls-files", f"core/round{n}", f"result/round{n}").decode().splitlines()
        for path in tracked:
            if re.search(r"(contract|risk|factor|report|conclusion|decision|summary)\.(py|md|json|csv)$", path, re.I):
                file = repo / path
                sources.append({"source": path, "sha256": sha256_file(file)})
    result = {"sources": sources, "memory": entries, "banned_mechanisms": list(BANNED),
              "r33_references": ["CONST_HALF", "ON_OFF_ONLY", "RESTORE_REJECT_DATES", "NO_CLEAN_RISK"]}
    write_json(dest, result)
    return result


def classification(record):
    text = " ".join(str(record.get(k, "")) for k in (
        "status", "decision", "pit_status", "promotion_status", "promotion_reason", "reason",
        "availability", "zoo_status", "redundancy_action", "baseline",
    )).lower()
    if re.search(r"pit.fail|pit.unver|point.in.time|blocked.pit", text):
        return "PIT_UNVERIFIED"
    if re.search(r"missing|coverage|blocked|insufficient.data", text):
        return "DATA_INCOMPLETE"
    if re.search(r"v5|r16_o01|fs00263", text):
        return "OTHER_BASELINE"
    if re.search(r"reject|no.improvement|not.passed|failed|淘汰", text) and record.get("values_constructed"):
        return "TESTED_UNSUPPORTED"
    if re.search(r"registered|skipped|not.run", text):
        return "REGISTERED_ONLY"
    return "VERIFY_EVIDENCE"


def normalize(formula):
    return re.sub(r"[\W_]+", "", str(formula).lower())


def duplicate(memory, factor):
    mechanism = normalize(factor.mechanism)
    for row in memory["memory"]:
        formula = normalize(row["formula"])
        if len(formula) >= 15 and (formula == mechanism or formula in mechanism):
            return f"Historical formula match: {row['source']} / {row['id']}"
    return None
