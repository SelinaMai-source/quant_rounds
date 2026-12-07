"""Construct frozen core-plus-new combinations and run native paired accounts."""
from itertools import combinations

import pandas as pd

from coalpha.factor import Factor
from coalpha.state import freeze
from core.round27.io import write_json, write_parquet
from core.round30_r7_v1.baseline import KEYS, SIG, apply_state, fuse, read
from core.round30_r7_v1.contract import COSTS, S0, STAGES, digest
from core.round34_r7_v1 import accounts, research
from core.round34_r7_v1.baseline import E0
from core.round34_r7_v1.core_factors import HEADS
from core.stock_readonly import sha256_file

CORE = "R34_CORE"
SELECTION = "selection_2022_2023"


def core_forecasts(repo, root, study, first, last):
    scores, models = {}, {}
    for head in HEADS:
        fields = study["core_features"][head.name]
        if not fields:
            raise ValueError(f"No stable core features for {head.name}")
        name = "core-" + digest(fields)[:16]
        scores[head.name], models[head.name] = accounts.refit_head(
            repo, root, head, fields, {}, name, first, last
        )
    gaps = pd.read_parquet(root / "data/risk_panel.parquet", columns=SIG + ["d1_open_gap"],
                           filters=[("signal_date", "<", pd.Timestamp(last + 1, 1, 1))])
    scores["fused"] = fuse(scores["five"], scores["ten"], gaps)
    return scores, models, gaps


def universe(rules):
    ids = sorted(rule["factor_id"] for rule in rules)
    if len(set(ids)) != len(ids):
        raise ValueError("New factors must have unique frozen IDs")
    return {f"R34_CORE_{digest(group)[:16]}": list(group)
            for size in range(1, len(ids) + 1) for group in combinations(ids, size)}


def _timing(alpha, risk, modifiers):
    if not modifiers:
        return apply_state(alpha, risk)
    original = risk.set_index("signal_date").allocation_multiplier
    hits = {name: pd.Series(False, index=original.index) for name in ("T1", "T2")}
    for rule, values in modifiers:
        signal = values.set_index("date").value.reindex(original.index) * rule["direction"]
        hits[rule["timing"]] |= signal.ge(rule["threshold"])
    allocation = original.mask(original.gt(0) & hits["T1"], original * .5)
    allocation = allocation.mask(original.eq(0) & hits["T2"], .25)
    return apply_state(alpha, allocation.rename("allocation_multiplier").reset_index())


def plans(repo, root, study, rules, matrix, bounds, stage, runner):
    first, last = pd.Timestamp(bounds[0]).year, pd.Timestamp(bounds[1]).year
    scores, core_models, gaps = core_forecasts(repo, root, study, first, last)
    risk_path = root / "private/strategies" / E0 / "daily_risk.parquet"
    risk = pd.read_parquet(risk_path, filters=[("signal_date", "<=", pd.Timestamp(bounds[1]))])
    reference = read(root / "audit/baseline_signal_manifest.json")
    if not rules:
        frames = {}
    else:
        frames = research.inputs(root, bounds[1])
    indexed = {row["factor_id"]: row for row in rules}
    timing, stock = {}, {}
    for key, rule in indexed.items():
        spec = Factor.from_dict(rule)
        frame = frames["day"] if spec.kind == "TIMING_DAY" else frames["stock"]
        values = runner.compute(spec, frame)
        if spec.kind == "TIMING_DAY":
            timing[key] = (rule, values)
        else:
            field = "r34_" + key[:16]
            series = values.rename(columns={"date": "trade_date"}).set_index(KEYS).value
            stock[key] = (field, series.mul(rule["direction"]).rename(field))

    output, predictors = {}, {}
    for code, group in {CORE: [], **matrix}.items():
        members = tuple(key for key in group if key in stock)
        if members and members not in predictors:
            head = HEADS[1]
            ten, fitted = accounts.refit_head(repo, root, head, study["core_features"][head.name],
                                               dict(stock[key] for key in members),
                                               "core-plus-" + digest([study["core_features"][head.name], members])[:16],
                                               first, last)
            predictors[members] = (fuse(scores["five"], ten, gaps), core_models | {"ten": fitted})
        alpha, models = predictors[members] if members else (scores["fused"], core_models)
        allocation = _timing(alpha.loc[alpha.signal_date.between(*bounds)], risk,
                             [timing[key] for key in group if key in timing])
        file = root / f"private/strategies/{code}/{stage}-signals.parquet"
        write_parquet(file, allocation)
        write_json(root / f"audit/{code}-{stage}-models.json", models)
        output[code] = (allocation, {
            "model_identity": digest(models),
            "data_version": digest([reference["data_version"], group, study["core_features"], sha256_file(file)]),
            "risk_state_sha256": reference["risk_state_sha256"],
        })
    return output


def select_primary(repo, root, core, rules, matrix, runner, args, *, finalized):
    from core.round30_r7_v1 import accounts as native

    bounds = core["identity"]["definition"]["selection"]
    selection = plans(repo, root, core, rules, matrix, bounds, SELECTION, runner)
    base = pd.read_parquet(root / f"private/strategies/{E0}/signals.parquet",
                           filters=[("signal_date", "<=", pd.Timestamp(bounds[1]))])
    selection[E0] = (base, read(root / "audit/baseline_signal_manifest.json"))
    stages = native.STAGES
    native.STAGES = stages | {SELECTION: bounds}
    try:
        accounts.run_stage(root, SELECTION, selection, args.workers, args.resume, fees=(S0,))
    finally:
        native.STAGES = stages

    cash = {code: read(root / SELECTION / "books" / S0 / code / "summary.json")["terminal_nav"]
            for code in selection}
    freeze(root / "audit/core_selection_control.json",
           {"bounds": bounds, "initial_cny": 300000, "fee": S0, "e0_terminal_cny": cash[E0],
            "core_terminal_cny": cash[CORE], "core_delta_cny": cash[CORE] - cash[E0]})
    if not finalized:
        return None
    best = min(matrix, key=lambda code: (-cash[code], len(matrix[code]), code), default=None)
    primary = best if best and cash[best] > max(cash[E0], cash[CORE]) else None
    evidence = {"primary": primary, "end": bounds[1], "matrix": matrix, "s0_terminal_nav": cash}
    freeze(root / "audit/combination_selection.json", evidence)
    return primary


def comparison_summary(root, stage, rows):
    core = rows[CORE]
    for code, fees in rows.items():
        for fee, item in fees.items():
            item["wealth_delta_vs_core"] = item["wealth_delta"] - core[fee]["wealth_delta"]
            item["account"].pop("books", None)
            item["e0"].pop("books", None)
    write_json(root / f"audit/{stage}-core-combinations.json", rows)


def evaluate(repo, root, core, rules, runner, args, *, finalized=True):
    matrix = universe(rules)
    primary = select_primary(repo, root, core, rules, matrix, runner, args, finalized=finalized)
    summaries = {}
    for stage, bounds in STAGES.items():
        jobs = plans(repo, root, core, rules, matrix, bounds, stage, runner)
        accounts.run_stage(root, stage, jobs, args.workers, args.resume)
        rows = {code: {fee: accounts.summarize(root, stage, code, fee) for fee in COSTS} for code in jobs}
        comparison_summary(root, stage, rows)
        summaries[stage] = rows
    if not finalized:
        return
    left, right = summaries.values()
    decisions = {code: "EXPLORATORY" for code in matrix}
    if primary:
        result = accounts.verdict(left[primary][S0], right[primary][S0])
        comparisons = [accounts.summarize(root, stage, primary, S0, comparator=CORE) for stage in STAGES]
        for item in comparisons:
            item["e0"].pop("books", None)
            item["account"].pop("books", None)
        write_json(root / "audit/primary_vs_core.json", comparisons)
        if result == "PAPER_TRADE_CANDIDATE":
            result = accounts.verdict(*comparisons)
        if result == "PAPER_TRADE_CANDIDATE" and any(
            block[primary][fee][metric] <= 0 for block in (left, right) for fee in COSTS
            for metric in ("wealth_delta", "wealth_delta_vs_core")
        ):
            result = "INSUFFICIENT_EVIDENCE"
        decisions[primary] = result
    write_json(root / "audit/combination_decisions.json", decisions)
