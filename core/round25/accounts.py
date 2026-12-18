"""Run the unmodified frozen allocator and native engine. Separate exposures and fees."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from multiprocessing import get_context
from time import monotonic

import pandas as pd

from core.local_executor import round7_fixed_sleeve_config, run_local_fixed_sleeve_backtest
from core.paths import MARKET_END, PREDICTION_START, RESULT_ROOT
from core.stock_readonly import load_prepared_market

from .common import (
    E0,
    MAN,
    OUT,
    PRIV,
    SIG,
    binding,
    dump,
    fingerprint,
    frozen,
)

_SOURCE = None
_PREPARED = None
_FRAMES = {}
COLS = SIG + ["score", "allocation_multiplier"]


def ordered(frame):
    return frame.sort_values(
        ["signal_date", "score", "instrument_id"],
        ascending=[True, False, True],
        kind="mergesort",
    ).reset_index(drop=True)


def top_keys(frame):
    return ordered(frame).groupby("signal_date", sort=False).head(2)[SIG]


def scenarios(overlay, events):
    """No promotion in S3--S5. S3R exactly reproduces the historical replacement diagnostic."""
    full = ordered(overlay)
    top = full.groupby("signal_date", sort=False).head(2)
    e = top.merge(events, how="left", on=SIG, validate="one_to_one")
    e = e[e.open_limit_up.notna()].copy()
    sealed = e.open_limit_up.eq(True)
    s4 = e.copy()
    s4.loc[s4.gap.ge(0.07), "allocation_multiplier"] *= 0.5
    blocked = pd.MultiIndex.from_frame(e.loc[sealed, SIG])
    replacement = (
        full[~pd.MultiIndex.from_frame(full[SIG]).isin(blocked)]
        .groupby("signal_date", sort=False)
        .head(2)
    )
    return {
        "S0": (full, None),
        "S1": (full, {"buy_extra_slippage_bps": 10}),
        "S2": (full, {"buy_extra_slippage_bps": 20}),
        "S3": (e.loc[~sealed, COLS], None),
        "S4": (s4[COLS], None),
        "S5": (e.loc[~e.gap.ge(0.09), COLS], None),
        "S3R": (replacement[COLS], None),
    }


def replacement_audit(frame, events):
    """S3R removes blocked original slots once. Later reserve names are never re-screened."""
    replacement = scenarios(frame, events)["S3R"][0]
    top = top_keys(frame)
    new = replacement[
        ~pd.MultiIndex.from_frame(replacement[SIG]).isin(pd.MultiIndex.from_frame(top))
    ]
    entries = new.merge(events, how="left", on=SIG, validate="one_to_one")
    active = entries.allocation_multiplier.gt(1e-6)
    sealed = entries.open_limit_up.eq(True)
    unknown = ~entries.opening_known.eq(True)
    unavailable = ~entries.tradable.eq(True)
    return {
        "replacement_count": len(entries),
        "replacement_positive_weight": int(active.sum()),
        "opening_limit": int(sealed.sum()),
        "positive_weight_opening_limit": int((active & sealed).sum()),
        "status_unknown": int(unknown.sum()),
        "ineligible_or_unknown": int(unavailable.sum()),
        "positive_weight_ineligible_or_unknown": int((active & unavailable).sum()),
        "selection_sha256": sha256(
            top_keys(replacement).to_csv(index=False).encode()
        ).hexdigest(),
    }


def overlay(task):
    from core.r225241_sleeve import apply_b03_o01

    code, scores = task
    frame = scores.rename("score").reset_index().rename(columns={"trade_date": "signal_date"})
    observed, _meta = apply_b03_o01(ordered(frame))
    if code == "V5":
        expected = pd.read_parquet(E0 / "overlayed.parquet").set_index(SIG).sort_index()
        pd.testing.assert_frame_equal(
            observed.set_index(SIG).sort_index()[expected.columns],
            expected,
            check_dtype=False,
            check_exact=True,
        )
    observed = ordered(observed[COLS])
    observed.to_parquet(PRIV / "overlays" / (code + ".parquet"), index=False)
    return code


def run_native(task):
    code, scenario = task
    frame, hooks = _FRAMES[code][scenario]
    dest = PRIV / "accounts" / code / scenario
    dest.mkdir(parents=True, exist_ok=True)
    keys = top_keys(frame)
    selection = sha256(keys.to_csv(index=False).encode()).hexdigest()
    t = monotonic()
    result = run_local_fixed_sleeve_backtest(
        frame,
        _PREPARED,
        config=round7_fixed_sleeve_config(exit_mode="close_from_d2"),
        start_date=PREDICTION_START,
        end_date=MARKET_END,
        validation_hooks=hooks,
    )
    nav = result["nav"][["trade_date", "total_asset"]].copy()
    if code == "V5":
        path = (
            E0
            if scenario == "S0"
            else next((RESULT_ROOT / "round22_5/execution").glob("R225_" + scenario + "_*"))
        )
        expected = pd.read_parquet(path / "nav.parquet", columns=["trade_date", "total_asset"])
        pd.testing.assert_frame_equal(
            nav.reset_index(drop=True),
            expected.reset_index(drop=True),
            check_dtype=False,
            check_exact=False,
            rtol=1e-12,
            atol=1e-7,
        )
    nav.to_parquet(dest / "nav.parquet", index=False)
    trades = result["trades"]
    trades.to_parquet(dest / "trades.parquet", index=False)
    summary = {
        "binding": _SOURCE,
        "code": code,
        "scenario": scenario,
        "sha256_top2": selection,
        "completed_trades": len(trades),
        "fee_schedule": "ROUND7_FLAT_5BP",
        "validation_hooks": hooks,
        "last_signal": str(frame.signal_date.max().date()),
        "last_exit": str(pd.Timestamp(trades.actual_exit_date.max()).date()),
        "nav_sha256": fingerprint(dest / "nav.parquet"),
        "top2_slots": len(keys),
    }
    dump(dest / "summary.json", summary)
    print("Native run", code, scenario, round(monotonic() - t, 2), "s", flush=True)
    return summary


def main():
    from core.replay_round7.inject import inject_round7_into_overlay_caches

    global _PREPARED, _SOURCE
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["anchor", "internal", "external"], required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 12:
        raise ValueError("Choose 1 to 12 workers")
    _SOURCE = binding(args.mode)
    if args.mode == "anchor":
        df = frozen().rename(columns={"base": "V5"})
    else:
        source = PRIV / (args.mode + ".parquet")
        meta = json.loads((OUT / (args.mode + "_model.json")).read_text())
        if fingerprint(source) != meta["prediction_sha256"]:
            raise ValueError("Frozen predictions changed")
        df = pd.read_parquet(source)
        if list(df) != meta["score_columns"] or not df.index.equals(frozen().index):
            raise ValueError("Unknown columns or nonmatching prediction keys")
        if args.mode == "internal" and (OUT / "anchor_accounts.json").exists():
            pd.testing.assert_series_equal(df.pop("V5"), frozen().base, check_names=False)
    ctx = get_context("fork")
    inject_round7_into_overlay_caches()
    (PRIV / "overlays").mkdir(exist_ok=True)
    with ctx.Pool(min(len(df.columns), args.jobs)) as pool:
        codes = pool.map(overlay, [(c, df[c]) for c in df])
    events = (
        pd.read_parquet(PRIV / "market.parquet")
        .reset_index()
        .rename(columns={"trade_date": "signal_date"})
    )
    for c in codes:
        frame = pd.read_parquet(PRIV / "overlays" / (c + ".parquet"))
        _FRAMES[c] = scenarios(frame, events)
    print("Loading prepared market", flush=True)
    _PREPARED = load_prepared_market(warmup_ma5=True)["prepared"]
    if not _PREPARED.market_lookup.index.is_unique:
        raise ValueError("Non-unique market keys")
    jobs = [(c, s) for c in codes for s in MAN["scenarios"]]
    with ctx.Pool(min(len(jobs), args.jobs)) as pool:
        receipts = pool.map(run_native, jobs, chunksize=1)
    if binding(args.mode) != _SOURCE:
        raise RuntimeError("Account sources changed during replay")
    dump(OUT / (args.mode + "_accounts.json"), receipts)
