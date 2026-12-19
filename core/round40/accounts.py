"""Native Round 7 execution. No changes to engine, fees or reference files."""

from __future__ import annotations

from multiprocessing import get_context

import pandas as pd

from core.local_executor import round7_fixed_sleeve_config, run_local_fixed_sleeve_backtest
from core.paths import MARKET_END, PREDICTION_START
from core.round7.runner import reconcile_labels
from core.stock_readonly import load_prepared_market

from .contract import ARCHIVE, CODES, COL, KEY, OUT, PRIVATE, SCENARIOS, digest, require, save

_MARKET = None
_FRAMES = {}


def prepare(spec):
    global _MARKET
    snapshot = load_prepared_market(warmup_ma5=True)
    require(all(snapshot[k] == v for k, v in spec["snapshot"].items()), "Unexpected snapshot")
    _MARKET = snapshot["prepared"]
    require(_MARKET.market_lookup.index.is_unique, "Duplicate market rows")
    return _MARKET


def ordered(frame):
    return frame.sort_values(
        ["signal_date", "score", "instrument_id"],
        ascending=[True, False, True],
        kind="stable",
        ignore_index=True,
    )


def top(frame):
    return ordered(frame).groupby("signal_date", sort=False).head(2).reset_index(drop=True)[COL]


def scenarios(frame, events):
    orders = top(frame)
    pairs = orders.join(events, on=KEY, how="left", validate="one_to_one")
    require(pairs.sealed.notna().all(), "Event missing")
    second = pairs.groupby("signal_date").cumcount().eq(1)

    def remove(mask):
        keep = pairs.loc[~mask, COL].copy()
        orphan = second.loc[keep.index] & keep.groupby("signal_date").cumcount().eq(0)
        keep.loc[orphan, "allocation_multiplier"] *= 0.1 / 0.3
        return keep.reset_index(drop=True)

    half = orders.copy()
    half.loc[pairs.gap.ge(0.07), "allocation_multiplier"] *= 0.5
    return {
        "S0": (orders, None),
        "S1": (orders, {"buy_extra_slippage_bps": 10}),
        "S2": (orders, {"buy_extra_slippage_bps": 20}),
        "S3": (remove(pairs.sealed), None),
        "S4": (half, None),
        "S5": (remove(pairs.gap.ge(0.09)), None),
    }


def folder(group, code, scenario):
    return PRIVATE / group / code / scenario


def native(job):
    group, code, scenario = job
    path = folder(*job)
    path.mkdir(parents=True, exist_ok=True)
    frame, hooks = _FRAMES[job]
    cfg = round7_fixed_sleeve_config(exit_mode="close_from_d2")
    require(
        cfg.rank_name_budget_nav_fractions == (0.3, 0.1)
        and cfg.top_k == 2
        and cfg.costs.sell_tax_bps == 5,
        "Execution contract mismatch",
    )
    res = run_local_fixed_sleeve_backtest(
        frame,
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
        f"Accounting failure {job}",
    )
    t = res["trades"]
    n = res["nav"][["trade_date", "total_asset"]]
    require(
        len(n) == 2076 and t.ret.notna().all() and not t.duplicated(KEY).any(),
        "Timeline or trades",
    )
    require(
        pd.MultiIndex.from_frame(t[KEY]).isin(pd.MultiIndex.from_frame(frame[KEY])).all(),
        "Non-selected fill",
    )
    if code == "R7_REF" and scenario == "S0" or group == "ALLNAN":
        pd.testing.assert_frame_equal(
            n.reset_index(drop=True),
            pd.read_parquet(ARCHIVE / "nav.parquet")[list(n)].reset_index(drop=True),
            check_exact=True,
            check_dtype=False,
        )
        pd.testing.assert_frame_equal(
            t.reset_index(drop=True),
            pd.read_parquet(ARCHIVE / "trades.parquet").reset_index(drop=True),
            check_exact=True,
            check_dtype=False,
        )
    if hooks is None:
        check = reconcile_labels(t)
        # Standalone close-only selection may reach rows with missing reference labels.
        # Record coverage separately; unmatched outcomes cannot participate in signal formation.
        if code == "R7_REF":
            require(check["status"] == "exact", "Reference labels")
    else:
        check = None
    for name, df in [("nav", n), ("trades", t), ("orders", frame)]:
        df.to_parquet(path / (name + ".parquet"), index=False)
    record = {
        "code": code,
        "scenario": scenario,
        "group": group,
        "completed_trades": len(t),
        "orders": len(frame),
        "active_days": frame.signal_date.nunique(),
        "nav_days": len(n),
        "fee_schedule": "ROUND7_FLAT_5BP",
        "validation_hooks": hooks,
        "label_check": check,
        "accounting_pass": True,
        "asset_identity_max_abs": m["asset_identity_max_abs"],
        "terminal_positions": m["terminal_positions"],
        **{
            name + "_sha256": digest(path / (name + ".parquet"))
            for name in ("nav", "trades", "orders")
        },
    }
    save(path / "receipt.json", record)
    print("Verified", job, len(t), flush=True)
    return record


def anchor(ref):
    job = ("accounts", "R7_REF", "S0")
    _FRAMES[job] = (top(ref), None)
    record = native(job)
    save(OUT / "anchor.json", dict(record, exact_nav=True, exact_trades=True))
    return record


def execute(groups, events, first, jobs=8):
    batch = []
    for group, orders in groups.items():
        for code in CODES[:6]:
            source = scenarios(orders[code], events)
            for s in SCENARIOS if group == "accounts" else ["S0"]:
                key = (group, code, s)
                if key == ("accounts", "R7_REF", "S0"):
                    continue
                _FRAMES[key] = source[s]
                batch.append(key)
    with get_context("fork").Pool(jobs) as pool:
        records = [first, *pool.map(native, batch, chunksize=1)]
    require(len(records) == 48, "Expected 36 native scenarios and 12 controls")
    save(OUT / "native_receipts.json", records)
