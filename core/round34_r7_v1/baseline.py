"""Independently replay and audit the fixed R7 Baseline V1."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
import yaml
from first_board_hermes import baseline as ranker, fixed_sleeve_backtest as engine

from core.round27.io import write_json, write_parquet
from core.round30_r7_v1 import accounts as native
from core.round30_r7_v1.baseline import SIG, fuse, read, scale, verify_hash
from core.round30_r7_v1.contract import COSTS, S0, STAGES, digest
from core.round33_r7_v1.contract import E0 as ARCHIVED_E0, PRIOR_E0
from core.round7.risk import auction_and_style
from core.stock_readonly import sha256_file

E0 = "R34_E0_R7V1"
STRATEGY = "R7_FS01122_DUAL90_10_CLEAN"


def prepare(repo, project, root):
    archived = project / "result/round33_r7_v1"
    from core.round33_r7_v1.inputs import verified_archive

    parent = read(repo / "configs/round34_r7_v1/preregistration.json")["parent"]
    source = lambda name: verified_archive(project, "round33_r7_v1", name, parent)
    identity = read(source("baseline_identity.json"))
    inherited = read(source("audit/inherited_data.json"))
    aliases = yaml.safe_load((repo / "configs/baselines/aliases.yaml").read_text())
    if identity["baseline_strategy_id"] != STRATEGY or any(
        aliases["current_research"][name] != STRATEGY for name in ("baseline_v1", "r7_v1")
    ):
        raise ValueError("Baseline identity mismatch")
    for module, key in ((ranker, "ranker_sha256"), (engine, "engine_sha256")):
        verify_hash(Path(module.__file__), identity[key])
    files = inherited["materialized"] | {
        f"private/scopes/{key}": value for key, value in inherited["baseline_scopes"].items()
    }
    for name, expected in files.items():
        original = archived / name
        verify_hash(original, expected)
        link = root / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(original.resolve())
        verify_hash(link, expected)
    contract = read(repo / "configs/round34_r7_v1/preregistration.json")
    write_json(root / "audit/preregistration.json", contract)
    write_json(root / "audit/inherited_data.json", inherited)
    write_json(root / "baseline_identity.json", identity | {
        "baseline_experiment_id": E0, "parent": parent, "prior_experiment_id": ARCHIVED_E0,
        "baseline_data_hash": inherited["data_version"],
    })
    manifests = ("audit/data_manifest.json", "audit/model_manifest.csv", "audit/cache_reuse.csv",
                 "audit/execution_chains.json", "audit/e0_parity.json")
    write_json(root / "audit/baseline_sources.json", {
        name: sha256_file(source(name)) for name in manifests
    })
    return inherited


def signals(project, root, inherited):
    five, ten = (pd.read_parquet(root / f"private/scopes/{head}_base.parquet")
                 for head in ("five", "ten"))
    panel = pd.read_parquet(root / "data/risk_panel.parquet")
    context = pd.read_parquet(root / "data/context.parquet")
    pre = fuse(five, ten, panel[SIG + ["d1_open_gap"]])
    active, risk, _ = scale(pre, context, auction_and_style(panel))
    old = project / "result/round31_r7_v1/private/strategies" / PRIOR_E0
    destination = root / "private/strategies" / E0
    proofs = {}
    for name, frame in (("pre_risk_fused", pre), ("daily_risk", risk), ("signals", active)):
        filename = f"{name}.parquet"
        pd.testing.assert_frame_equal(frame, pd.read_parquet(old / filename), check_exact=True)
        write_parquet(destination / filename, frame)
        proofs[name] = sha256_file(destination / filename)
    identity = {
        "model_identity": digest(inherited["baseline_scopes"]),
        "data_version": inherited["data_version"],
        "risk_state_sha256": proofs["daily_risk"],
    }
    write_json(root / "audit/baseline_signal_manifest.json", proofs | identity)
    return pre, risk, active, identity


def replay(repo, project, root, workers, resume):
    inherited = prepare(repo, project, root)
    _, _, active, identity = signals(project, root, inherited)
    native.ROOT, native.RESUME = root, resume
    native.SIGNALS[E0] = active
    native.IDENTITIES[E0] = identity
    native.setup_market(root, inherited)
    tasks = [(stage, fee, E0) for stage in STAGES for fee in COSTS]
    with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=get_context("fork")) as pool:
        list(pool.map(partial(native._book, baseline=E0), tasks))
    archived = project / "result/round33_r7_v1"
    proof = {}
    for stage in STAGES:
        local_index = archived / stage / "book_index.json"
        from core.round33_r7_v1.inputs import verified_archive
        commit = read(root / "baseline_identity.json")["parent"]
        verify_hash(local_index, sha256_file(verified_archive(
            project, "round33_r7_v1", f"{stage}/book_index.json", commit)))
        index = read(local_index)
        proof[stage] = {}
        for fee in COSTS:
            ref = next(row for row in index if row["experiment"] == ARCHIVED_E0 and row["fee"] == fee)
            original = archived / stage / "books" / fee / ARCHIVED_E0
            current = root / stage / "books" / fee / E0
            for name, details in ref["books"].items():
                verify_hash(original / name, details["sha256"])
                pd.testing.assert_frame_equal(pd.read_parquet(original / name),
                                              pd.read_parquet(current / name), check_exact=True)
            summary = read(current / "summary.json")
            assert summary["terminal_nav"] == ref["terminal_nav"]
            assert summary["completed_trades"] == ref["completed_trades"]
            proof[stage][fee] = {
                "status": "EXACT", "ledger_types": len(ref["books"]),
                "terminal_nav": summary["terminal_nav"], "completed_trades": summary["completed_trades"],
            }
    write_json(root / "audit/e0_parity.json", proof)
    return proof


def require_parity(root):
    proof = read(root / "audit/e0_parity.json")
    if any(proof[stage][fee]["status"] != "EXACT" for stage in STAGES for fee in COSTS):
        raise ValueError("E0 parity required")
    return proof
