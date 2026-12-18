"""Exact development replay in the archived S0 executor. No future sessions are appended."""

import gc
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from core.local_executor import round7_fixed_sleeve_config, run_local_fixed_sleeve_backtest
from core.stock_readonly import ensure_stock_src_on_path

from .inputs import END, MAN, OUT, PRIVATE, SIG, START, digest, dump, verify
from .signals import (
    CODES,
    DAY,
    attribution,
    concentration,
    correlation,
    order,
    rerank,
    residuals,
)

MARKET = None
FRAMES = {}


def build():
    active = pd.concat(
        [pd.read_parquet(PRIVATE / f"active-{y}.parquet") for y in range(2017, 2024)],
        ignore_index=True,
    )
    if active.trade_date.max() > pd.Timestamp(END):
        raise ValueError("Outside development")
    slots = pd.read_parquet(PRIVATE / "slots.parquet")
    raw = slots.merge(concentration(active), on=SIG, how="left", validate="one_to_one")
    raw["RESID20"] = residuals(raw)
    raw.to_parquet(PRIVATE / "observations.parquet", index=False)
    enabled = raw.allocation_multiplier.notna()
    FRAMES["V5"] = order(raw[enabled])[SIG + ["score", "allocation_multiplier"]].reset_index(
        drop=True
    )
    check = attribution(raw)
    rows = []
    for code in CODES:
        reranked, audit = rerank(raw, code)
        corr = correlation(raw[code], raw.score, raw[DAY])
        FRAMES[code] = reranked[reranked.allocation_multiplier.notna()][
            SIG + ["score", "allocation_multiplier"]
        ].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            FRAMES[code][[DAY, "score", "allocation_multiplier"]],
            FRAMES["V5"][[DAY, "score", "allocation_multiplier"]],
            check_exact=True,
        )
        active_rows = audit[audit.allocation_multiplier.notna()]
        rows.append(
            {
                "code": code,
                "valid_names": int(raw[code].notna().sum()),
                "candidate_names": len(raw),
                "valid_days": len(corr),
                "mean_daily_spearman_vs_base": float(corr.mean()),
                "kept_scores": True,
                "kept_multipliers": True,
                "missing_no_movement": True,
                "tie_fallback_days": int(audit.loc[audit.tie_fallback, DAY].nunique()),
                "changed_first": int((active_rows.slot.eq(1) & active_rows.changed).sum()),
                "changed_second": int((active_rows.slot.eq(2) & active_rows.changed).sum()),
                "changed_positive_second": int(
                    (
                        active_rows.slot.eq(2)
                        & active_rows.changed
                        & active_rows.allocation_multiplier.gt(1.0e-6)
                    ).sum()
                ),
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "attribution.csv", index=False)
    dump(OUT / "orthogonality.json", check)


def native(code):
    frame = FRAMES[code]
    frame.to_parquet(PRIVATE / (code + "-scores.parquet"), index=False)
    result = run_local_fixed_sleeve_backtest(
        frame,
        MARKET,
        config=round7_fixed_sleeve_config(exit_mode="close_from_d2"),
        start_date=START,
        end_date=END,
    )
    nav = result["nav"][["trade_date", "total_asset"]].reset_index(drop=True)
    if not nav.trade_date.between(pd.Timestamp(START), pd.Timestamp(END)).all():
        raise ValueError("Window error")
    nav.to_parquet(PRIVATE / (code + "-nav.parquet"), index=False)
    evidence = {
        "code": code,
        "scenario": "S0",
        "fees": "ROUND7_FLAT_5BP",
        "days": len(nav),
        "completed": len(result["trades"]),
        "score_sha256": digest(PRIVATE / (code + "-scores.parquet")),
        "nav_sha256": digest(PRIVATE / (code + "-nav.parquet")),
        "manifest_sha256": digest(MAN),
    }
    if code == "V5":
        anchor = pd.read_parquet(PRIVATE / "anchor.parquet")
        pd.testing.assert_series_equal(nav.trade_date, anchor.trade_date, check_exact=True)
        matches = np.isclose(nav.total_asset, anchor.total_asset, atol=1.0e-7, rtol=1.0e-12)
        if not matches[:-2].all():
            raise ValueError("Baseline parity failed")
        dump(
            OUT / "parity.json",
            {
                "verified_window": len(nav),
                "different_boundary_days": int((~matches).sum()),
                "final_difference": float(nav.total_asset.iat[-1] - anchor.total_asset.iat[-1]),
                "first": str(nav.trade_date.min().date()),
                "last": str(nav.trade_date.max().date()),
            },
        )
    print("Native S0", code, "verified", flush=True)
    return evidence


def main():
    global MARKET
    verify()
    ensure_stock_src_on_path()
    from first_board_hermes.fixed_sleeve_backtest import prepare_fixed_sleeve_market

    build()
    gc.collect()
    print("Frozen rankings. Preparing native market", flush=True)
    quotes = pd.concat(
        [pd.read_parquet(PRIVATE / f"quotes-{y}.parquet") for y in range(2017, 2024)],
        ignore_index=True,
    )
    if quotes.trade_date.max() > pd.Timestamp(END):
        raise ValueError("Unexpected quotes")
    MARKET = prepare_fixed_sleeve_market(quotes, ma_window=5)
    if not MARKET.market_lookup.index.is_unique:
        raise ValueError("Repeated quote keys")
    rows = [native("V5")]
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("fork")) as pool:
        rows.extend(pool.map(native, CODES))
    pd.DataFrame(rows).to_csv(OUT / "evidence.csv", index=False)
