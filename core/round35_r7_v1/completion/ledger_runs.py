"""Native G0 and G2 execution with reusable controls and behavioral summaries."""
from pathlib import Path

import numpy as np
import pandas as pd

from coalpha.state import freeze
from core.round27.io import write_json, write_text
from core.round30_r7_v1.baseline import read
from core.round30_r7_v1.contract import COSTS, digest
from core.round34_r7_v1 import accounts
from core.round35_r7_v1 import router
from core.round35_r7_v1.contract import E0, E1, FREQUENCIES, PILOT, S0, SELECTION, STAGES
from core.stock_readonly import sha256_file

from .preparation import CONTROLS

LEGACY_FACTOR = "state_9a8b85b2b7241277"
EXPERT_PAIR = "E0_E1"
FIXED_STATIC = ("STATIC_E0", "STATIC_E1")


def identity(mode, state_id, freq, risk):
    return f"{mode}__{state_id}__{EXPERT_PAIR}__{freq}__{risk.upper()}__v2"


def receipt(root, stage, code, fee):
    return root / stage / "books" / fee / code


def static(root, stage, code, fee, legacy, legacy_stage, legacy_code):
    dest = receipt(root, stage, code, fee)
    src = receipt(legacy, legacy_stage, legacy_code, fee)
    meta = read(src / "summary.json")
    if dest.exists() and dest.resolve() != src.resolve():
        raise ValueError("Control ledger association changed")
    if not dest.exists():
        for item, rec in meta["books"].items():
            if sha256_file(src / item) != rec["sha256"]:
                raise ValueError("Existing control ledger changed")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(src.resolve(), target_is_directory=True)


def control_codes(risk):
    return [f"{name}__{risk.upper()}" for name in FIXED_STATIC] + [
        identity("G2", f"control_{field}", "monthly", risk) for field in CONTROLS]


def build_controls(replay, legacy, *, pilot=False, selection=False):
    if pilot:
        stages = {"v2_dev_pilot": PILOT}
        origin = "pilot_2020_2021"
    elif selection:
        stages = {"v2_selection": SELECTION}
        origin = "selection_2022_2023"
    else:
        stages = STAGES
        origin = None
    risks = ("fixed",) if pilot or selection else ("fixed", "top2")
    first = PILOT[0] if pilot else SELECTION[0]
    fees = (S0,) if pilot or selection else tuple(COSTS)
    plans, logs = {}, []
    replay_stage = {}
    for name in stages:
        replay_stage[name] = {fee: [] for fee in fees}
        for risk in risks:
            for static_code, expert in zip(FIXED_STATIC, (E0, E1), strict=True):
                ours = f"{static_code}__{risk.upper()}"
                original = f"{expert}__{risk}"
                for fee in fees:
                    src = receipt(legacy, origin or name, original, fee)
                    if src.is_dir():
                        static(replay.root, name, ours, fee, legacy, origin or name, original)
                    else:
                        plans[ours] = replay.static(expert, risk)
                        replay_stage[name][fee].append(ours)
            for field in CONTROLS:
                freqs = FREQUENCIES if origin is None and field == "recent_edge" else ("monthly",)
                for freq in freqs:
                    code = identity("G2", f"control_{field}", freq, risk)
                    if code not in plans:
                        values = replay.state[["date", field]].rename(columns={field: "value"})
                        plans[code], rows = replay.routed(code, values, freq, first, risk, edge_floor=0)
                        logs.append(rows.assign(variant=code))
                    for fee in fees:
                        replay_stage[name][fee].append(code)
    if any(codes for fee_matrix in replay_stage.values() for codes in fee_matrix.values()):
        from core.round35_r7_v1.experts import run_books
        run_books(replay.root, stages, plans, replay_stage, replay.workers, True)
    name = next(iter(stages)) if origin else "formal"
    write_text(replay.root / f"control_logs_{name}.csv", pd.concat(logs).to_csv(index=False))
    return stages


def replay_feature(replay, key, feature, *, scale, stages, frequencies, risks, fees, mode):
    plans = {}
    decisions = {}
    for freq in frequencies:
        for risk in risks:
            code = identity(mode, key, freq, risk)
            plans[code], decisions[code] = replay.routed(code, feature, freq, scale[0], risk,
                                                        edge_floor=.001 if mode == "G0" else 0.)
    replay.books(stages, plans, fees)
    return decisions, plans


def nav(root, stage, code, fee):
    return pd.read_parquet(receipt(root, stage, code, fee) / "nav.parquet")


def endnav(root, stage, code, fee=S0):
    return read(receipt(root, stage, code, fee) / "summary.json")["terminal_nav"]


def changes(root, stage, left, right, fee, subset):
    a, b = [receipt(root, stage, code, fee) for code in (left, right)]
    key = ["signal_date", "selection_rank"]
    pa, pb = (pd.read_parquet(x / "plans.parquet", columns=key + ["instrument_id"]) for x in (a, b))
    pair = pa.merge(pb, on=key, how="outer", suffixes=("_a", "_b"), validate="one_to_one")
    top = pair.instrument_id_a.fillna("").ne(pair.instrument_id_b.fillna("")) & pair.signal_date.between(*subset)
    sets = []
    for folder in (a, b):
        orders = pd.read_parquet(folder / "orders.parquet")
        orders = orders.loc[orders.execution_date.between(*subset) & orders.side.eq("buy")]
        shape = {}
        for label, mask in (("orders", orders.status.notna()), ("filled", orders.status.eq("FILLED"))):
            selected = orders.loc[mask].copy()
            selected["tuple"] = list(zip(selected.instrument_id, selected.status, selected.quantity.fillna(0), strict=True))
            shape[label] = selected.groupby("execution_date").tuple.agg(lambda x: tuple(sorted(x)))
        sets.append(shape)
    out = {}
    for field in sets[0]:
        x, y = sets[0][field].align(sets[1][field], join="outer")
        out[field + "_changed_dates"] = int(x.fillna("").ne(y.fillna("")).sum())
    return {"top2_changed_dates": int(pair.loc[top, "signal_date"].nunique()), **out}


def account_metrics(root, stage, code, fee, bounds, *, comparator=None):
    a = nav(root, stage, code, fee)
    all_sessions = a.trade_date.dt.date.astype(str)
    selector = a.trade_date.between(*bounds)
    selected = a.loc[selector]
    metrics = accounts._span(a, *bounds)
    summary = read(receipt(root, stage, code, fee) / "summary.json")
    costs = pd.read_parquet(receipt(root, stage, code, fee) / "costs.parquet")
    local = costs.loc[costs.trade_date.between(*bounds)]
    expense_cols = [x for x in ("commission", "transfer_fee", "stamp_tax", "slippage_cost") if x in local]
    row = {
        "stage": stage, "code": code, "fee": fee,
        "account_start": all_sessions.iloc[0], "account_end": all_sessions.iloc[-1],
        "metric_start": str(selected.trade_date.iloc[0].date()), "metric_end": str(selected.trade_date.iloc[-1].date()),
        **metrics, "cost_cny": float(local[expense_cols].sum().sum()),
        "turnover": float(local.notional.sum() / selected.total_asset.mean()) if "notional" in local else None,
        "peak_exposure": float((selected.market_value / selected.total_asset).max()),
        "account_nav_sha256": summary["books"]["nav.parquet"]["sha256"],
    }
    if comparator:
        other = nav(root, stage, comparator, fee)
        pd.testing.assert_series_equal(a.trade_date, other.trade_date, check_exact=True)
        other_metrics = accounts._span(other, *bounds)
        d = a.loc[selector, "daily_return"].to_numpy() - other.loc[selector, "daily_return"].to_numpy()
        row |= {"comparator": comparator, "comparator_return": other_metrics["return"],
                "comparator_max_drawdown": other_metrics["max_drawdown"],
                "relative_return": row["return"] - other_metrics["return"],
                "terminal_delta": row["terminal_nav"] - other_metrics["terminal_nav"],
                **changes(root, stage, code, comparator, fee, bounds)}
        return row, d
    return row


def track_ids(stage, fee, code):
    return f"{code}__{fee}__{stage}"


def legacy_pilot(legacy, root, workers):
    path = root / "legacy_pilot.json"
    if path.exists():
        return read(path)
    st = pd.read_parquet(legacy / "private/state_inputs.parquet", filters=[("date", "<=", pd.Timestamp(PILOT[1]))])
    target = pd.read_parquet(legacy / "private/router_targets.parquet", filters=[("date", "<=", pd.Timestamp(PILOT[1]))])
    features = pd.read_parquet(legacy / "private/generation" / f"{LEGACY_FACTOR}-development.parquet")
    replay = router.Replay(root, st, target, workers, True)
    stage = "legacy_v2_pilot"
    modes = ("G0", "G2")
    plans = {f"{key}__FIXED": replay.static(code, "fixed") for key, code in zip(FIXED_STATIC, (E0, E1), strict=True)}
    logs = []
    for mode in modes:
        id_ = identity(mode, LEGACY_FACTOR, "monthly", "fixed")
        plans[id_], decision = replay.routed(id_, features, "monthly", PILOT[0], "fixed",
                                             edge_floor=.001 if mode == "G0" else 0.)
        logs.append(decision.loc[decision.entry_date.between(*PILOT)].assign(mode=mode, variant=id_))
    replay.books({stage: PILOT}, plans, tuple(COSTS))
    log = pd.concat(logs)
    write_text(root / "legacy_pilot_decisions.csv", log.to_csv(index=False))
    compare, outcomes = [], []
    for mode in modes:
        block = log.loc[log["mode"].eq(mode)]
        checks = block.loc[block.scheduled]
        code = identity(mode, LEGACY_FACTOR, "monthly", "fixed")
        outcomes.append({"mode": mode, "checks": len(checks), "state_hits": int(checks.state_hit.sum()),
                         "e1_checks": int(checks.expert_id.eq(E1).sum()), "actual_switches": int(block.actual_switch.sum()),
                         "e1_days": int(block.expert_id.eq(E1).sum())})
        for fee in COSTS:
            for comparator in plans:
                if not comparator.startswith("STATIC"):
                    continue
                row, d = account_metrics(root, stage, code, fee, PILOT, comparator=comparator)
                low, high, pval = router._block(d)
                compare.append(row | {"mode": mode, "ci_lower": low, "ci_upper": high, "p": pval})
    write_text(root / "legacy_pilot_accounts.csv", pd.DataFrame(compare).to_csv(index=False))
    expected = {"G0": 737956.4922198206, "G2": 760753.3437479204}
    assert all(abs(endnav(root, stage, identity(m, LEGACY_FACTOR, "monthly", "fixed")) - v) < .01
               for m,v in expected.items())
    archive = {"status": "REPRODUCED", "retrospective": True, "modes": outcomes,
               "materialized_accounts": len(plans) * len(COSTS), "old_candidate_counted": False}
    freeze(path, archive)
    return archive
