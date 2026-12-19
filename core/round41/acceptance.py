"""Final fixed historical comparison restricted to the reference and admitted policy."""

from __future__ import annotations

import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import first_board_hermes.fixed_sleeve_backtest as engine
from core.local_executor import round7_fixed_sleeve_config, run_local_fixed_sleeve_backtest
from core.paths import MARKET_END, PREDICTION_START
from core.round7.runner import reconcile_labels
from core.round40.accounts import scenarios, top
from core.round40.contract import (
    ARCHIVE,
    COL,
    KEY,
    PANEL,
    RISK,
    ROOT,
    SCENARIOS,
    digest,
    read,
    require,
    save,
)
from core.round40.external import EXPECTED, _manifest, _readonly
from core.round40.strategies import opening
from core.round40.target import _history
from core.stock_readonly import load_prepared_market

from .development import DAY, END, OUT, PRIVATE, START, market_state
from .experiment import adjust, rolling_percentile, verify

REF = "R7_REF"
SMOOTH = "P2_SMOOTH"
_MARKET = None
_JOBS = {}


def authorize():
    verify()
    lock = read(OUT / "acceptance_lock.json")
    path = OUT / "development_gate.json"
    require(lock["development_gate_sha256"] == digest(path), "Development selection changed")
    gate = read(path)
    for name, h in gate["inputs"].items():
        require(digest(ROOT / name) == h, "Changed evidence " + name)
    (row,) = [x for x in gate["policy_results"] if x["code"] == SMOOTH]
    require(
        lock["allowed"] == [REF, SMOOTH]
        and gate["eligible"] == [SMOOTH]
        and row["passes"]
        and row["winning_years"] >= 4
        and row["mean_ret"] < 0,
        "Authorization",
    )
    return lock


def signals(directory, index, last):
    require(not directory.resolve().is_relative_to(ROOT), "External only")
    _readonly(directory, directory=True)
    checks, h = _manifest(directory, "risk", set())
    prior = read(OUT / "reference_audit.json")["sources"]
    require(h == prior["manifest_sha256"], "Delivery changed")
    out = pd.DataFrame(index=index)
    for group, k, sha in EXPECTED:
        if group != "risk":
            continue
        path = _readonly(directory / group / (k + ".parquet"))
        require(sha == checks[k] == prior[k[:8]] == digest(path), "Value hash mismatch")
        require(
            pq.read_schema(path).names == ["date", "instrument_id", "value"],
            "Unexpected fields",
        )
        d = pd.read_parquet(path, filters=[("date", ">=", START), ("date", "<=", last)])
        out[k[:8]] = d.set_index(
            ["date", "instrument_id"], verify_integrity=True
        ).value.reindex(index)
    require(np.isfinite(out.values).all(), "Missing signal")
    return out


def create(directory, lock):
    last = pd.Timestamp(lock["last_signal"])
    ref = pd.read_parquet(RISK, columns=COL)
    require(
        ref.signal_date.min() >= START and ref.signal_date.max() == last, "Unexpected parent"
    )
    x = (
        pd.read_parquet(
            PANEL,
            filters=[("trade_date", ">=", START), ("trade_date", "<=", last)],
            columns=[
                "trade_date",
                "instrument_id",
                "next1_date",
                "g0_turnover",
                "actual_exit_date",
                "label_exit_rule_net",
            ],
        )
        .rename(columns={"trade_date": DAY})
        .set_index(KEY, verify_integrity=True)
    )
    nav = pd.read_parquet(ARCHIVE / "nav.parquet", columns=["trade_date"])
    require(nav.trade_date.max() == pd.Timestamp(lock["full"][1]), "No market extension")
    state = market_state(x, pd.DatetimeIndex(nav.trade_date, name=DAY))
    idx = pd.MultiIndex.from_frame(ref[KEY])
    raw = signals(directory, idx, last)
    values = raw.groupby(level=DAY).rank(pct=True, ascending=False).mean(axis=1, skipna=False)
    selected = top(ref)
    runner = selected[selected.groupby(DAY).cumcount().eq(1)].reset_index(drop=True)
    slot = pd.MultiIndex.from_frame(runner[KEY])
    runner["risk"] = values.reindex(slot).to_numpy()
    # No later maturity can enter the calibrated CDF. Regime uses earlier exit dates only.
    runner["actual_exit_date"] = (
        x.actual_exit_date.where(x.actual_exit_date.le(END)).reindex(slot).to_numpy()
    )
    runner["history_n"] = _history(
        runner.signal_date, runner.risk, runner.actual_exit_date
    ).history_n
    pct = rolling_percentile(runner)
    runner = runner.join(state, on=DAY, validate="many_to_one")
    gate = runner.recent_high_turnover_net.lt(0)
    reduction = np.where(
        gate & np.isfinite(pct), 0.7 * np.clip((pct - 0.75) / 0.25, 0.0, 1.0), 0.0
    )
    weights = pd.Series(1.0 - reduction, index=slot)
    orders = {REF: selected, SMOOTH: adjust(selected, weights)}
    for code, frame in orders.items():
        old = pd.read_parquet(PRIVATE / "accounts" / code / "S0/orders.parquet")
        pd.testing.assert_frame_equal(
            old, frame.loc[frame.signal_date.lt(END)].reset_index(drop=True), check_exact=True
        )
    runner["weight"] = weights.to_numpy()
    runner.to_parquet(PRIVATE / "smooth_final.parquet", index=False)
    return orders, x


def run_one(task):
    code, scenario = task
    require(code in (REF, SMOOTH), "Unregistered design")
    orders, hooks = _JOBS[task]
    cfg = round7_fixed_sleeve_config()
    require(
        cfg.costs.sell_tax_bps == 5 and cfg.rank_name_budget_nav_fractions == (0.3, 0.1),
        "Costs",
    )
    res = run_local_fixed_sleeve_backtest(
        orders,
        _MARKET,
        config=cfg,
        start_date=PREDICTION_START,
        end_date=MARKET_END,
        validation_hooks=hooks,
    )
    m = res["report"]["metrics"]
    require(
        m["max_live_sleeves"] <= 2
        and min(m["minimum_sleeve_cash"], m["minimum_cash"]) >= -1e-9
        and m["asset_identity_max_abs"] <= 1e-6
        and m["terminal_positions"] == 0,
        "Accounting",
    )
    nav = res["nav"][["trade_date", "total_asset"]].reset_index(drop=True)
    t = res["trades"].reset_index(drop=True)
    if hooks is None:
        require(reconcile_labels(t)["status"] == "exact", "Mismatch against labels")
    if scenario == "S0":
        dev = pd.read_parquet(PRIVATE / "accounts" / code / "S0/nav.parquet")
        pd.testing.assert_frame_equal(
            nav.loc[nav.trade_date.le(END)], dev, check_exact=True, check_dtype=False
        )
        if code == REF:
            pd.testing.assert_frame_equal(
                nav,
                pd.read_parquet(ARCHIVE / "nav.parquet")[list(nav)],
                check_exact=True,
                check_dtype=False,
            )
            pd.testing.assert_frame_equal(
                t,
                pd.read_parquet(ARCHIVE / "trades.parquet"),
                check_exact=True,
                check_dtype=False,
            )
    path = PRIVATE / "acceptance" / code / scenario
    path.mkdir(exist_ok=True, parents=True)
    for name, df in [("orders", orders), ("nav", nav), ("trades", t)]:
        df.to_parquet(path / (name + ".parquet"), index=False)
    print("Verified", task, len(t), flush=True)
    return {
        "code": code,
        "scenario": scenario,
        "terminal_positions": int(m["terminal_positions"]),
        "last_exit": str(t.actual_exit_date.max().date()),
        "last_nav": str(nav.trade_date.max().date()),
        "trades": len(t),
        "accounting_verified": True,
        "sell_tax_bps": 5,
        "extra_bps": (hooks or {}).get("buy_extra_slippage_bps", 0),
        **{
            name + "_sha256": digest(path / (name + ".parquet"))
            for name in ("orders", "trades", "nav")
        },
    }


def main(directory):
    global _MARKET
    lock = authorize()
    dependency = read(ROOT / "result/round40/frozen_manifest.json")
    require(
        digest(Path(engine.__file__)) == dependency["sha256"]["stock_executor"],
        "Use original engine",
    )
    frames, x = create(directory, lock)
    print("Development order prefixes match. Loading registered market.", flush=True)
    snap = load_prepared_market(warmup_ma5=True)
    require(all(snap[k] == val for k, val in dependency["snapshot"].items()), "Market changed")
    _MARKET = snap["prepared"]
    events = opening(x, _MARKET)
    for c, frame in frames.items():
        for s, (f, hooks) in scenarios(frame, events).items():
            _JOBS[c, s] = (f, hooks)
    # If stress removes the leader, compare only the original leader keys.
    idx = pd.MultiIndex.from_frame(frames[REF].groupby(DAY).head(1)[KEY])

    def first_preserved(c, scenario):
        a = _JOBS[c, scenario][0].groupby(DAY).head(1).reset_index(drop=True)
        return a.loc[pd.MultiIndex.from_frame(a[KEY]).isin(idx)].reset_index(drop=True)

    for s in SCENARIOS:
        pd.testing.assert_frame_equal(
            first_preserved(REF, s), first_preserved(SMOOTH, s), check_exact=True
        )
    primary = run_one((REF, "S0"))
    with get_context("fork").Pool(6) as pool:
        records = [
            primary,
            *pool.map(run_one, [k for k in _JOBS if k != (REF, "S0")], chunksize=1),
        ]
    require(authorize() == lock, "Lock changed")
    save(OUT / "acceptance_receipts.json", records)
    print("Acceptance complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--external-factor-dir", type=Path, required=True)
    main(p.parse_args().external_factor_dir)
