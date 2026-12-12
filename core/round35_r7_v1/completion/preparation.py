"""Bind reusable input evidence and build isolated previous-close state frames."""
from pathlib import Path
from hashlib import sha256
import json
import subprocess

import numpy as np
import pandas as pd

from coalpha.state import freeze
from core.round27.io import write_json, write_parquet, write_text
from core.round30_r7_v1.baseline import KEYS, fit_panel, read
from core.round30_r7_v1.contract import COSTS
from core.round7.contract import FIVE_HEAD, GAP_FLOOR, TEN_HEAD
from core.stock_readonly import sha256_file
from core.round35_r7_v1 import states
from core.round35_r7_v1.contract import E0, E1

FIELDS = {
    "g_flow": {"unit": "decimal price return", "meaning": "high minus low opening gap groups formed by prior-close flow share; same matched events as p_flow", "history": 60},
    "p_flow": {"unit": "decimal net return", "meaning": "high minus low post-entry net exit outcome from the same matured cohorts as g_flow", "history": 60},
    "g_seal": {"unit": "decimal price return", "meaning": "high minus low opening gap groups formed by prior-close seal persistence; same matched events as p_seal", "history": 60},
    "p_seal": {"unit": "decimal net return", "meaning": "high minus low post-entry net exit outcome from the same matured cohorts as g_seal", "history": 60},
    "outside_reference_fraction": {"unit": "fraction 0 to 1", "meaning": "share of previous-close candidates outside the 5th to 95th percentile of the prior mature training reference for one expert's optional input", "history": 1},
    "normalized_location_shift": {"unit": "training interquartile ranges", "meaning": "previous-close candidate median of the optional input minus training median, divided by the fixed training interquartile range", "history": 1},
}
CONTROLS = tuple(states.CONTROL_FIELDS)
FAMILIES = {
    "flow_payoff": ["g_flow", "p_flow"],
    "seal_payoff": ["g_seal", "p_seal"],
    "input_stability": ["outside_reference_fraction", "normalized_location_shift"],
}
BASELINE_START = "2018-01-01"
DEV_END = "2021-12-31"
FINAL_END = "2026-11-30"


def initialize(repo, legacy, root, framework):
    protocol = read(repo / "configs/round35_r7_v1/completion_v2.json")
    protocol["fee_parameters"] = COSTS
    freeze(root / "preregistration.json", protocol)
    proof = read(legacy / "audit/delivery_manifest.json")
    paths = ["data/market.parquet", "data/five_train.parquet", "data/ten_train.parquet",
             "data/five_candidates.parquet", "data/ten_candidates.parquet", "data/risk_panel.parquet",
             "data/opening_quotes.parquet", "data/context.parquet", "private/matured_pairs.parquet",
             "private/router_targets.parquet", f"private/strategies/{E0}/pre_risk_fused.parquet",
             f"private/strategies/{E0}/daily_risk.parquet", f"private/experts/{E1}/fused.parquet",
             f"private/experts/{E1}/training.json", "audit/e0_parity.json", "audit/forced_expert_parity.json",
             "audit/ablations_complete.json", "audit/inherited_data.json", *proof["reports"]]
    execution = (
        "core/local_executor.py", "src/first_board_hermes/fixed_sleeve_backtest.py",
        "core/round7/contract.py", "core/round30_r7_v1/contract.py",
    )
    archive_hashes = {name: sha256_file(legacy / name) for name in paths}
    sources = read(legacy / "audit/inherited_data.json")
    for name, expected in (sources["materialized"] | proof["reports"]).items():
        if name in archive_hashes and archive_hashes[name] != expected:
            raise ValueError(f"Reused artifact differs from its verified receipt: {name}")
    pairs = read(legacy / "matured_pair_manifest.json")
    for name, key in (("private/matured_pairs.parquet", "pairs_sha256"),
                      ("private/router_targets.parquet", "targets_sha256")):
        if archive_hashes[name] != pairs[key]:
            raise ValueError(f"Reused opportunity cache differs: {name}")
    for name, key in (("quant_fetch", repo), ("framework_fetch", framework)):
        ref = "origin/round35_r7_v1_regime" if name == "quant_fetch" else "origin/因子_v2"
        resolved = subprocess.check_output(["git", "-C", str(key), "rev-parse", ref], text=True).strip()
        lock = root / f"audit/{name}.json"
        if not lock.exists():
            freeze(lock, {"ref": ref, "commit": resolved})
    for sub in ("data", "private/experts", "private/strategies", "private/scopes"):
        link = root / sub
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to((legacy / sub).resolve(), target_is_directory=True)
        if link.resolve() != (legacy / sub).resolve():
            raise ValueError(f"Unexpected cache source: {sub}")
    for name in ("baseline_signal_manifest", "inherited_data", "preregistration"):
        dest = root / f"audit/{name}.json"
        if not dest.exists():
            dest.symlink_to((legacy / f"audit/{name}.json").resolve())
    freeze(root / "reuse_manifest.json", {
        "reference_native_books_verified": proof["native_books_verified"], "baseline_checks": 8,
        "forced_expert_checks": 16, "training_contract": list(execution[2:]),
        "registered_ablations": 27, "data_version": sources["data_version"],
        "source_artifacts": archive_hashes, "execution_sources": {x: sha256_file(repo / x) for x in execution},
    })
    return protocol


def _events(legacy, end):
    limit = pd.Timestamp(end)
    filters = [("trade_date", "<=", limit)]
    five = pd.read_parquet(legacy / "data/five_candidates.parquet", filters=filters)
    ten = pd.read_parquet(legacy / "data/ten_candidates.parquet",
                          columns=KEYS + [TEN_HEAD.target, TEN_HEAD.label_end_column], filters=filters)
    opening = pd.read_parquet(legacy / "data/opening_quotes.parquet", filters=filters,
                              columns=KEYS + ["entry_date", "known_gap", "open_reason"])
    panel = five.merge(ten, on=KEYS, validate="one_to_one").merge(opening, on=KEYS, validate="one_to_one")
    panel = panel.loc[panel.trade_date.ge(BASELINE_START) & panel.open_reason.eq("ok")
                      & panel.known_gap.ge(GAP_FLOOR)].copy()
    panel["board_regime"] = states.board_regime(panel)
    train = pd.read_parquet(legacy / "data/five_train.parquet", filters=filters)
    pieces = []
    for year, rows in panel.groupby(panel.trade_date.dt.year):
        fit = fit_panel(FIVE_HEAD, train, year)
        low, high = fit.g0_amount_log.quantile([1/3, 2/3])
        rows = rows.loc[rows.g0_amount_log.notna()].copy()
        rows["liquidity"] = np.select([rows.g0_amount_log.le(low), rows.g0_amount_log.ge(high)], [0, 2], default=1)
        for series, field in (("flow", states.EXPERT_FIELD), ("seal", states.SEAL)):
            lo, hi = fit[field].quantile([1/3, 2/3])
            z = rows.loc[rows[field].notna()].copy()
            z["role"] = np.select([z[field].le(lo), z[field].ge(hi)], ["lo", "hi"], default="")
            z = z.loc[z.role.ne(""), KEYS + ["entry_date", "known_gap", "board_regime", "liquidity", "role",
                                           TEN_HEAD.target, TEN_HEAD.label_end_column]]
            z["family"] = series
            z["label_known"] = z[TEN_HEAD.target].notna() & z[TEN_HEAD.label_end_column].le(limit)
            pieces.append(z)
    events = pd.concat(pieces, ignore_index=True)
    keys = ["family", "trade_date", "board_regime", "liquidity"]
    x = events.groupby(keys + ["role"]).agg(
        n=("role", "size"), known=("label_known", "sum"), g=("known_gap", "mean"),
        p=(TEN_HEAD.target, "mean"), label_end=(TEN_HEAD.label_end_column, "max"), entry=("entry_date", "max"))
    hi, lo = (x.xs(r, level="role") for r in ("hi", "lo"))
    hi, lo = hi.align(lo, join="inner", axis=0)
    clean = hi.n.eq(hi.known) & lo.n.eq(lo.known)
    t = pd.DataFrame({
        "g": (hi.g - lo.g).where(clean), "p": (hi.p - lo.p).where(clean),
        "available_at": pd.concat([hi.label_end, lo.label_end, hi.entry, lo.entry], axis=1).max(axis=1).where(clean)
                        + pd.Timedelta(hours=16),
        "weight": np.minimum(hi.n, lo.n), "known": clean,
    }).reset_index()
    events = events.merge(t[keys + ["known", "available_at"]], on=keys, validate="many_to_one")
    if end == DEV_END:
        hidden = ~events.known
        events.loc[hidden, [TEN_HEAD.target, TEN_HEAD.label_end_column]] = [np.nan, pd.NaT]
        events.loc[hidden, "label_known"] = False
    return events, t


def materialize(legacy, root, *, development):
    folder = root / ("private/development" if development else "private/confirmation")
    end = DEV_END if development else FINAL_END
    values = folder / "state.parquet"
    labels = folder / "target.parquet"
    memo = folder / "identity.json"
    if all(p.is_file() for p in (values, labels, memo)):
        receipt = read(memo)
        if receipt["state_sha256"] == sha256_file(values) and receipt["target_sha256"] == sha256_file(labels):
            return folder
    ts = pd.Timestamp(end)
    event, matched = _events(legacy, end)
    prev = pd.read_parquet(legacy / "private/state_inputs.parquet", filters=[("date", "<=", ts)])
    days = prev.signal_date.to_list()
    positions = {day: i for i, day in enumerate(days)}
    matched["position"] = matched.trade_date.map(positions)
    eligible = matched.loc[matched.known & matched.position.notna()]
    supplement = []
    for i, row in enumerate(prev[["date", "available_at"]].itertuples(index=False)):
        part = eligible.loc[eligible.position.between(i - 59, i) & eligible.available_at.le(row.available_at)]
        item = {"date": row.date}
        for family in ("flow", "seal"):
            selected = part.loc[part.family.eq(family)]
            n = selected.trade_date.nunique()
            item[f"support_{family}"] = int(n)
            for field in ("g", "p"):
                item[f"{field}_{family}"] = (
                    float(np.average(selected[field], weights=selected.weight)) if n >= 15 else np.nan)
        supplement.append(item)
    keep = ["date", "signal_date", "available_at", *CONTROLS, *FAMILIES["input_stability"]]
    panel = prev[keep].merge(pd.DataFrame(supplement), on="date", validate="one_to_one")
    if not panel.available_at.lt(panel.date).all():
        raise ValueError("State is unavailable at the intended decision")
    target = pd.read_parquet(legacy / "private/router_targets.parquet", filters=[("date", "<=", ts)])
    late = ~target.label_end_time.lt(ts + pd.Timedelta(days=1))
    target.loc[late, ["target", "label_end_time"]] = [np.nan, pd.NaT]
    write_parquet(values, panel)
    write_parquet(labels, target)
    write_parquet(folder / "matched_event_lineage.parquet", event)
    write_json(memo, {"end": end, "state_sha256": sha256_file(values), "target_sha256": sha256_file(labels),
                      "event_sha256": sha256_file(folder / "matched_event_lineage.parquet"), "events": len(event),
                      "coverage": {k: float(panel[k].notna().mean()) for k in FIELDS},
                      "field_dictionary": FIELDS, "families": FAMILIES})
    if development:
        write_json(root / "data_dictionary.json", {"state_fields": FIELDS, "families": FAMILIES,
                    "target": "future 20 entry sessions average of expert B minus A native cash-adjusted net PnL / 120000 CNY",
                    "timestamp_zone": "Asia/Shanghai", "availability": "previous exchange-session archived close or last matured underlying exit",
                    "raw_source": "Hermes archived daily bars, limits, money flow and archived minute feature inputs",
                    "corporate_actions": "use inherited native market snapshots and execution cashflow",
                    "case_normalization": "returns as decimals; price CNY/share and volume shares",
                    "training_reference": "frozen prior annual three-year fit before prediction year"})
    return folder
