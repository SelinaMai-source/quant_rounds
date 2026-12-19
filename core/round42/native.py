"""Run the locked order sets through the unchanged account and reconcile each ledger."""

from __future__ import annotations

from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from core.local_executor import round7_fixed_sleeve_config, run_local_fixed_sleeve_backtest
from core.paths import MARKET_END, PREDICTION_START
from core.round7.runner import reconcile_labels
from core.round40.accounts import scenarios, top
from core.round40.contract import ARCHIVE, COL, KEY, RISK, SCENARIOS, digest, require, save
from core.round40.strategies import opening
from core.stock_readonly import ensure_stock_src_on_path, load_prepared_market

from .registry import OUT, PRIVATE, REF, REL, A, control_dir
from .signals import apply

_MARKET = None
_JOBS = {}
CUT = pd.Timestamp("2024-12-31")


def shuffled(raw):
    rng = np.random.default_rng(42042)
    result = raw.copy()
    values = raw.to_numpy()
    for positions in raw.groupby(level=0, sort=True).indices.values():
        result.iloc[positions] = values[rng.permutation(positions)]
    return result


def _equal(left, right):
    pd.testing.assert_frame_equal(
        left.reset_index(drop=True),
        right.reset_index(drop=True),
        check_exact=True,
        check_dtype=False,
    )


def _work(job):
    code, scenario = job
    orders, hooks = _JOBS[job]
    cfg = round7_fixed_sleeve_config()
    require(
        cfg.costs.sell_tax_bps == 5
        and cfg.top_k == 2
        and cfg.rank_name_budget_nav_fractions == (0.3, 0.1),
        "Costs or weights changed",
    )
    ledger = run_local_fixed_sleeve_backtest(
        orders,
        _MARKET,
        config=cfg,
        start_date=PREDICTION_START,
        end_date=MARKET_END,
        validation_hooks=hooks,
    )
    m = ledger["report"]["metrics"]
    require(
        m["max_live_sleeves"] <= 2
        and min(m["minimum_sleeve_cash"], m["minimum_cash"]) >= -1e-9
        and m["asset_identity_max_abs"] <= 1e-6
        and m["terminal_positions"] == 0,
        "Cash or terminal check",
    )
    nav = ledger["nav"][["trade_date", "total_asset"]].reset_index(drop=True)
    t = ledger["trades"].reset_index(drop=True)
    require(len(nav) == 2076 and len(t) > 0, "Account length")
    if hooks is None:
        require(reconcile_labels(t)["status"] == "exact", "Trade labels")
    archive = None
    if scenario == "ALLNAN" or (scenario == "S0" and code == REF):
        archive = ARCHIVE
    if scenario == "S0" and code in REL:
        archive = control_dir(code)
    if archive:
        _equal(nav, pd.read_parquet(archive / "nav.parquet", columns=list(nav)))
        _equal(t, pd.read_parquet(archive / "trades.parquet"))
    folder = PRIVATE / "accounts" / code / scenario
    folder.mkdir(parents=True, exist_ok=True)
    result = {
        "code": code,
        "scenario": scenario,
        "completed_trades": len(t),
        "nav_days": len(nav),
        "archive_match": archive is not None,
        "sell_tax_bps": 5,
        "accounting_verified": True,
        "extra_buy_bps": (hooks or {}).get("buy_extra_slippage_bps", 0),
        "asset_identity_max_abs": float(m["asset_identity_max_abs"]),
    }
    for name, frame in [("orders", orders), ("trades", t), ("nav", nav)]:
        path = folder / (name + ".parquet")
        frame.to_parquet(path, index=False)
        result[name + "_sha256"] = digest(path)
    print(code, scenario, len(t), flush=True)
    return result


def _native_plans(raw, lock):
    reference = top(pd.read_parquet(RISK, columns=COL))
    frames = {
        REF: reference,
        **{c: pd.read_parquet(control_dir(c) / "orders.parquet", columns=COL) for c in REL},
    }
    policy = apply(raw, OUT)
    require(
        set(policy) == {c for c, d in lock["plans"].items() if d["status"] == "READY"},
        "Authorization",
    )
    frames.update(policy)
    jobs = {}
    future = raw.copy()
    future.loc[future.index.get_level_values(0) > CUT] *= -1
    for label, data in [
        ("ALLNAN", raw * np.nan),
        ("SHUFFLE", shuffled(raw)),
        ("FUTURE", future),
    ]:
        trial = apply(data, OUT, label)
        require(trial.keys() == policy.keys(), "Control mismatch")
        for c, f in trial.items():
            if label == "ALLNAN":
                _equal(f, reference)
            if label == "FUTURE":
                _equal(f[f.signal_date <= CUT], policy[c][policy[c].signal_date <= CUT])
                require(not f.equals(policy[c]), "Ineffective future input change")
            jobs[c, label] = (top(f), None)
    return frames, jobs


def _leader(frame, keys):
    return frame[pd.MultiIndex.from_frame(frame[KEY]).isin(keys)]


def _diagnostics(frames, policy):
    details = {}
    for c in policy:
        location = PRIVATE / "accounts" / c
        before = pd.read_parquet(location / "S0/nav.parquet")
        after = pd.read_parquet(location / "FUTURE/nav.parquet")
        _equal(before[before.trade_date <= CUT], after[after.trade_date <= CUT])
        details[c] = {
            "unchanged_nav_days": int(before.trade_date.le(CUT).sum()),
            "future_cut": str(CUT.date()),
            "allnan_matches_archived_nav_trades": True,
        }
        if c != A:
            continue
        ref = frames[REF]
        current = frames[c]
        _equal(ref[KEY + ["score"]], current[KEY + ["score"]])
        changed = ref.allocation_multiplier > current.allocation_multiplier
        require(
            (ref.allocation_multiplier >= current.allocation_multiplier).all()
            and (ref.groupby("signal_date").cumcount()[changed] == 1).all(),
            "Unprotected first slot",
        )
        actual = pd.read_parquet(
            ARCHIVE / "trades.parquet", columns=KEY + ["actual_exit_date", "ret"]
        )
        hits = ref.loc[changed, KEY].merge(actual, on=KEY, how="left", validate="one_to_one")
        details[c]["reduced_orders"] = len(hits)
        details[c]["first_tickets_unchanged"] = int(ref.signal_date.nunique())
        details[c]["hit_attribution"] = {}
        for name, block in [
            ("full", hits),
            ("dev", hits[hits.actual_exit_date < "2024-01-01"]),
            ("holdout", hits[hits.actual_exit_date >= "2024-01-01"]),
        ]:
            r = block.ret.dropna()
            details[c]["hit_attribution"][name] = {
                "reference_exits": len(r),
                "mean_net": float(r.mean()) if len(r) else None,
                "median_net": float(r.median()) if len(r) else None,
                "loss_below_5pct": int(r.lt(-0.05).sum()),
                "wins_above_10pct": int(r.gt(0.1).sum()),
            }
    return details


def run(spec, lock, panel, raw):
    global _MARKET, _JOBS
    ensure_stock_src_on_path()
    import first_board_hermes.fixed_sleeve_backtest as engine

    require(
        digest(Path(engine.__file__)) == spec["sha256"]["stock_executor"],
        "Wrong execution engine",
    )
    frames, checks = _native_plans(raw, lock)
    print("Frozen plans and placebo orders verified", flush=True)
    snap = load_prepared_market(warmup_ma5=True)
    require(all(snap[k] == v for k, v in spec["snapshot"].items()), "Snapshot changed")
    _MARKET = snap["prepared"]
    events = opening(panel, _MARKET)
    _JOBS = {
        (c, s): job
        for c, frame in frames.items()
        for s, job in scenarios(frame, events).items()
    }
    _JOBS.update(checks)
    if A in frames:
        primary = pd.MultiIndex.from_frame(frames[REF].groupby("signal_date").head(1)[KEY])
        for s in SCENARIOS:
            _equal(_leader(_JOBS[REF, s][0], primary), _leader(_JOBS[A, s][0], primary))
    ref = _work((REF, "S0"))
    with get_context("fork").Pool(8) as pool:
        receipts = [ref, *pool.map(_work, [k for k in _JOBS if k != (REF, "S0")], chunksize=1)]
    policy = [c for c in frames if c != REF and c not in REL]
    save(OUT / "native_checks.json", _diagnostics(frames, policy))
    save(OUT / "native_receipts.json", receipts)
