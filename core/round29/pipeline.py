"""Verified base reuse, real incremental fits and the 104 native Round29 accounts."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import json

import numpy as np
import pandas as pd

from core.round27.io import write_json, write_parquet
from core.round28 import train as factory
from core.round28.analysis import analyze_stage, phase_label_audit
from core.round28.backtest import overlay
from core.round28.contract import HEADS, STAGES, COSTS, digest
from core.round28.data import sources
from core.round28_1.budget import validated_scope
from core.round28_1.lots import decompose
from core.round28_1.shared import account, ledger_index, verify_round28
from core.round2.overlays import breadth_tier_multiplier
from core.round8.contract import B01A
from core.round16.backtest import factor_signal_dates
from core.stock_readonly import sha256_file

from .contract import E0, FEATURES, MAIN

ROOT = PREPARED = None
SCORES = {}
RESUME = True


def setup_inputs(project, root, old):
    meta = json.loads((old / "audit/run_record.json").read_text())
    for filename in ("market.parquet", "open_gap.parquet"):
        source = old / "data" / filename
        target = root / "data" / filename
        if target.is_symlink() and target.resolve() != source.resolve():
            raise RuntimeError(f"unexpected target in Round29 data: {filename}")
        if not target.exists():
            target.symlink_to(source)
        if sha256_file(target) != sha256_file(source):
            raise RuntimeError(f"non-matching account input: {filename}")
    gate = json.loads((old / "audit/preregistration.json").read_text())["economic_gate"]
    write_json(root / "audit/economic_gate.json", gate)
    return meta


def train(project, root, old, workers, resume):
    factory.prepare(project, root)
    plan = factory.correlation_plan(root, FEATURES)
    original = pd.read_csv(old / "audit/model_hashes.csv")
    base = original.loc[original["variant"].eq("base")].copy()
    source_columns = ["year", "head", "seed", "cache_id", "model_sha256", "prediction_sha256"]
    base[source_columns].to_csv(root / "audit/reused_baseline_fits.csv", index=False)
    fit_meta = []
    entries = []
    today = json.loads((root / "audit/preregistration.json").read_text())
    feature_meta = json.loads((root / "audit/factor_construction.json").read_text())
    bundle = digest([today["sha256"], feature_meta["factor_panel_sha256"], feature_meta["implementation_sha256"]])
    for (head, year), (fit, candidates) in factory.FOLD_DATA.items():
        contract = HEADS[head]
        features = list(contract.features)
        fit_fields = factory.KEYS + [contract.target, contract.label_end_column] + features
        matches = base.loc[base["head"].eq(head) & base["year"].eq(year)]
        if len(matches) != 5 or not matches["fit_values_sha256"].eq(factory.frame_digest(fit[fit_fields])).all() or not matches[
            "forecast_values_sha256"].eq(factory.frame_digest(candidates[factory.KEYS + features])).all():
            raise RuntimeError(f"The original E0 fit or prediction inputs differ for {head}/{year}")
        for fid, column in FEATURES.items():
            entries.append((head, year, fid, column, None))
            dropped = plan[head, year, fid]
            if dropped:
                entries.extend([(head, year, f"{fid}_remove", None, dropped),
                                (head, year, f"{fid}_replace", column, dropped)])
    payloads = ((job, *factory.FOLD_DATA[job[:2]], root, bundle, resume) for job in entries)
    scopes, oof = {}, []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for (head, year, spec), predictions, meta, scores in pool.map(factory.fit_variant, payloads):
            scopes[(head, year, spec)] = predictions
            fit_meta.extend(meta)
            oof.append(scores)
    base_oof = pd.read_csv(old / "factors/head_oof.csv").query('variant == "base"')
    pd.concat([base_oof, pd.DataFrame(oof)], ignore_index=True).to_csv(root / "factors/head_oof.csv", index=False)
    for head in HEADS:
        original_scope = validated_scope(old, head, "base")
        write_parquet(root / "private/scopes" / f"{head}_base.parquet", original_scope)
        fallback = {year: group for year, group in original_scope.groupby(original_scope["signal_date"].dt.year)}
        for spec in sorted({s for h, _, s in scopes if h == head}):
            joined = pd.concat([scopes.get((head, year, spec), fallback[year]) for year in factory.YEARS], ignore_index=True)
            write_parquet(root / "private/scopes" / f"{head}_{spec}.parquet", joined)
    candidates = pd.DataFrame(fit_meta)
    reference = base[["head", "year", "fit_mask_sha256", "forecast_mask_sha256"]].drop_duplicates()
    checked = candidates.merge(reference, on=["head", "year"], suffixes=("", "_E0"), validate="many_to_one")
    for column in ("fit_mask_sha256", "forecast_mask_sha256"):
        if not checked[column].eq(checked[f"{column}_E0"]).all():
            raise AssertionError(f"Round29 original mask drift: {column}")
    if not (pd.to_datetime(checked["max_label_maturity"]).dt.year < checked["year"]).all():
        raise AssertionError("maturity leak")
    candidates.to_csv(root / "audit/model_hashes.csv", index=False)
    scope_hashes = {file.name: sha256_file(file) for file in sorted((root / "private/scopes").glob("*.parquet"))}
    group = candidates.groupby(["head", "year", "variant"])["prediction_sha256"].nunique()
    proofs = {"status": "COMPLETE", "reused_seed_fits": len(base), "new_seed_fits": len(candidates),
              "conditioned_seed_fits": int((~candidates["variant"].isin(FEATURES)).sum()),
              "seed_groups_with_exact_file_equality": int(group.eq(1).sum()), "seed_groups": len(group),
              "matched_masks": True, "2026_max_label_maturity": str(candidates.loc[candidates["year"].eq(2026), "max_label_maturity"].max()),
              "scope_sha256": scope_hashes, "train_bundle": bundle,
              "implementation_sha256": digest([sha256_file(Path(__file__)), sha256_file(Path(factory.__file__)), sha256_file(Path(__file__).resolve().parents[2] / "src/first_board_hermes/baseline.py")])}
    write_json(root / "audit/fit_verification.json", proofs)


def _run_book(task):
    stage, fee, code = task
    row = account(ROOT, PREPARED, stage, fee, code, SCORES[code], E0, resume=RESUME)
    print(stage, fee, code, f"{row['terminal_nav']:,.2f}", flush=True)
    return row


def backtest(project, root, old, workers, resume):
    global ROOT, PREPARED, SCORES, RESUME
    from first_board_hermes.fixed_sleeve_backtest import prepare_fixed_sleeve_market

    ROOT, RESUME = root, resume
    _, _, prepared = sources(project)
    p = root / "private/scopes"
    scopes = {f.stem: pd.read_parquet(f) for f in p.glob("*.parquet")}
    gapped = pd.read_parquet(root / "private/gaps.parquet")
    ctx = pd.read_parquet(prepared / "context.parquet").set_index("trade_date")
    breadth = breadth_tier_multiplier(ctx["market_up_ratio"], B01A["t1"], B01A["t2"], B01A["t3"])
    veto = factor_signal_dates(pd.read_parquet(prepared / "option_factors_daily.parquet"), "PUT_SKEW25")
    configs = dict(MAIN)
    for fid in FEATURES:
        for head in HEADS:
            for kind in ("remove", "replace"):
                variant = f"{fid}_{kind}"
                if f"{head}_{variant}" in scopes:
                    configs[f"R29_{fid}_{head.upper()}_{kind.upper()}"] = (variant, "base") if head == "five" else ("base", variant)
    for code, (five, ten) in configs.items():
        scores = overlay(scopes[f"five_{five}"], scopes[f"ten_{ten}"], gapped, breadth, veto)
        SCORES[code] = scores.sort_values(["signal_date", "score", "instrument_id"], ascending=[True, False, True], kind="stable")
    ids = set(pd.concat([scores.groupby("signal_date", sort=False).head(2) for scores in SCORES.values()])["instrument_id"])
    bars = pd.read_parquet(root / "data/market.parquet")
    PREPARED = prepare_fixed_sleeve_market(bars.loc[bars["instrument_id"].isin(ids)])
    del bars
    tasks = [(stage, fee, code) for stage in STAGES for fee in COSTS for code in configs]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        rows = list(pool.map(_run_book, tasks))
    for stage in STAGES:
        write_json(root / stage / "book_index.json", [r for r in rows if r["stage"] == stage])
    for stage in STAGES:
        for fee in COSTS:
            for ledger in ("nav", "trades", "rejections", "costs"):
                base = pd.read_parquet(old / stage / "books" / fee / "R28_E0" / f"{ledger}.parquet")
                run = pd.read_parquet(root / stage / "books" / fee / E0 / f"{ledger}.parquet")
                pd.testing.assert_frame_equal(base, run, check_exact=True)
    ledger_index(root, rows)
    write_json(root / "audit/accounts.json", {"status": "COMPLETE", "new_main_books": len(STAGES)*len(COSTS)*len(MAIN),
               "conditional_books": len(rows)-len(STAGES)*len(COSTS)*len(MAIN), "same_e0_account_as_round28": True,
               "actual_run_total": len(rows), "main_families": len(MAIN)-1,
               "conditional_variants": len(configs)-len(MAIN), "configs": configs})


def verified_fit_cache(root):
    proof = root / "audit/fit_verification.json"
    if not proof.exists():
        return False
    fit = json.loads(proof.read_text())
    frozen = json.loads((root / "audit/preregistration.json").read_text())
    data = json.loads((root / "audit/factor_construction.json").read_text())
    expected = digest([frozen["sha256"], data["factor_panel_sha256"], data["implementation_sha256"]])
    if fit["train_bundle"] != expected:
        return False
    for name, signature in fit["scope_sha256"].items():
        path = root / "private/scopes" / name
        if not path.exists() or sha256_file(path) != signature:
            return False
    return True


def finish(args, project, root):
    old = verify_round28(project, root / "audit")
    setup_inputs(project, root, old)
    need_fits = not args.resume or not verified_fit_cache(root)
    if need_fits:
        train(project, root, old, args.workers, args.resume)
    if args.through == "train":
        return
    if need_fits or not (root / "audit/accounts.json").exists():
        backtest(project, root, old, args.workers, args.resume)
    if args.through == "backtest":
        return
    from .diagnostics import evidence
    from .report import report
    if not args.resume or not (root / "factors/diagnostic_evidence.csv").exists():
        evidence(project, root, old)
    for stage in STAGES:
        if need_fits or not (root / stage / "summary.csv").exists() or not (root / stage / "lot_attribution.csv").exists():
            analyze_stage(project, root, stage, main=MAIN, baseline=E0)
            folder = root / stage / "books" / "ROUND7_FLAT_5BP"
            records = [{"experiment": name, **decompose(folder / E0, folder / name)[0]} for name in list(MAIN)[1:]]
            pd.DataFrame(records).to_csv(root / stage / "lot_attribution.csv", index=False)
    if args.through == "analysis":
        return
    phase_label_audit(project, root)
    report(project, root, old)
    if args.publish:
        from core.round28_1.publish import publish
        publish(root, "round29", None)
