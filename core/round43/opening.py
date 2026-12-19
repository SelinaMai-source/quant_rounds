"""Recover the development capture and replay the eligible opening orders only."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from core.local_executor import round7_fixed_sleeve_config, run_local_fixed_sleeve_backtest
from core.round40.accounts import top
from core.round40.contract import KEY, digest, read, require, save
from core.round41.development import END, START, baseline_trades, original
from core.round41.native import verify_parent

from . import auction
from .capture import keys
from .registry import A1, A2, ARCH, OUT, PRIVATE, REF, SPEC, verify

FOLDER = PRIVATE / "dev_auction"


def recover(source, spec):
    for k, h in spec["auction_archive"].items():
        require(digest(source / k) == h, "Development archive changed")
    files = read(source / "local_checksums.json")
    (FOLDER / "snapshots").mkdir(parents=True, exist_ok=True)
    copied = {}
    for k, h in files.items():
        if not k.startswith("snapshots/") and k not in (
            "keys.parquet",
            "auction_features.parquet",
        ):
            continue
        src = source / k
        require(
            src.resolve().is_relative_to(source.resolve())
            and not src.is_symlink()
            and digest(src) == h,
            "Bad input",
        )
        dst = FOLDER / k
        require(dst.resolve().is_relative_to(FOLDER.resolve()), "Unsafe file")
        if not dst.exists():
            shutil.copyfile(src, dst)
        require(digest(dst) == h, "Copied content differs")
        copied[k] = h
    save(FOLDER / "checksums.json", copied)
    df = pd.read_parquet(FOLDER / "auction_features.parquet")
    key = ["trade_date", "instrument_id", "next1_date", "code"]
    pd.testing.assert_frame_equal(
        df[key].sort_values(key, ignore_index=True),
        keys(dev=True)[key].sort_values(key, ignore_index=True),
        check_dtype=False,
    )
    require(len(copied) == df.next1_date.nunique() + 2, "Incomplete day files")
    stamp = df.match_trade_time
    require(
        stamp.dropna().ge((df.next1_date + pd.Timedelta("09:25:00"))[stamp.notna()]).all(),
        "Misordered match",
    )
    # These are completed prints. Neither same-second stamps nor earlier indicative
    # quotes establish availability of the final matched price and amount before matching.
    df["pre_match_proven"] = False
    recalc = [
        df.match_amount.where(df.matched_price.notna())
        / df.daily_amount.where(df.daily_amount.gt(0)),
        df.d1_open_gap / np.log1p(100 * df.auc_amt_to_yest),
        df.matched_price / df.indicative_0920 - 1,
    ]
    for field, v in zip(auction.FIELDS, recalc, strict=True):
        np.testing.assert_allclose(v, df[field], atol=1e-14, rtol=0, equal_nan=True)
        require(
            df[field + "_available_at"].equals(stamp.where(df[field].notna())),
            "Wrong availability",
        )
    return df


def _simulate(orders, market):
    config = round7_fixed_sleeve_config(exit_mode="close_from_d2")
    require(
        config.costs.sell_tax_bps == 5
        and config.rank_name_budget_nav_fractions == (0.30, 0.10),
        "R7 terms",
    )
    result = run_local_fixed_sleeve_backtest(
        orders,
        market,
        config=config,
        start_date=START.date(),
        end_date=END.date(),
        validation_hooks={"allow_terminal_open": True},
    )
    metrics = result["report"]["metrics"]
    require(
        metrics["max_live_sleeves"] <= 2
        and metrics["asset_identity_max_abs"] <= 1e-6
        and min(metrics["minimum_cash"], metrics["minimum_sleeve_cash"]) >= -1e-9,
        "Native accounting",
    )
    nav = result["nav"][["trade_date", "total_asset"]]
    trades = result["trades"]
    require(nav.trade_date.max() == END and trades.actual_exit_date.max() <= END, "Late close")
    return nav, trades, metrics["terminal_positions"]


def passes(wins, ret):
    return bool(wins >= 4 and len(ret) > 0 and ret.mean() < 0)


def main(archive):
    import first_board_hermes.fixed_sleeve_backtest as engine

    spec = verify()
    require(
        digest(Path(engine.__file__)) == spec["inputs"]["cutoff_engine"],
        "Use local cutoff engine",
    )
    features = recover(archive, spec)
    status = auction.develop(features, OUT)
    reference = top(original())
    plans = auction.orders(features, OUT)
    require(
        status[A1]["proven_complete_rows"] == 0 and A2 not in plans,
        "Unexpected pre-match observations",
    )
    # Both perturbations preserve observation provenance. No trade may use a post-match print.
    for mode in ("ALLNAN", "SHUFFLE", "FUTURE"):
        altered = features.copy()
        if mode == "ALLNAN":
            altered[auction.FIELDS] = np.nan
        elif mode == "SHUFFLE":
            order = altered.groupby("next1_date").sample(frac=1, random_state=43043)
            idx = altered.sort_values("next1_date", kind="stable").index
            altered.loc[idx, auction.FIELDS] = order[auction.FIELDS].to_numpy()
        else:
            altered.loc[altered.next1_date > "2022-12-30", auction.FIELDS] *= -1
        pd.testing.assert_frame_equal(
            auction.orders(altered, OUT)[A1], reference, check_exact=True
        )
    print("Auction development gate", status, flush=True)
    bars = pd.read_parquet(ARCH / "market.parquet")
    require(pd.to_datetime(bars.trade_date).max() == END, "Late price")
    market = engine.prepare_fixed_sleeve_market(bars, ma_window=5)
    meta = {
        "registered": digest(SPEC),
        "timing_controls": ["ALLNAN", "SHUFFLE", "FUTURE"],
        "copied_sha256": digest(FOLDER / "checksums.json"),
        "accounts": {},
    }
    for code, frame in {REF: reference, **plans}.items():
        nav, trades, open_count = _simulate(frame, market)
        verify_parent(nav, trades)
        curve = nav.set_index("trade_date").total_asset
        annual = (1 + curve.pct_change(fill_method=None)).groupby(curve.index.year).prod() - 1
        if code == REF:
            ref_years = annual
        cut = frame[frame.allocation_multiplier.lt(reference.allocation_multiplier)]
        ret = (
            cut[KEY].merge(baseline_trades()[KEY + ["ret"]], on=KEY, validate="one_to_one").ret
        )
        wins = int((annual > ref_years).sum())
        folder = PRIVATE / "dev/private/accounts" / code / "S0"
        folder.mkdir(parents=True, exist_ok=True)
        detail = {
            "archive_match": True,
            "open_positions": int(open_count),
            "wins": wins,
            "reduced_orders": len(cut),
            "matched_exits": len(ret),
            "mean_net": float(ret.mean()) if len(ret) else None,
            "eligible": passes(wins, ret),
            "status": "REFERENCE" if code == REF else "STOPPED_AT_DEV",
        }
        for k, v in (("nav", nav), ("trades", trades), ("orders", frame)):
            p = folder / (k + ".parquet")
            v.to_parquet(p, index=False)
            detail[k + "_sha256"] = digest(p)
        meta["accounts"][code] = detail
    save(OUT / "opening_native.json", meta)
    print("Native reconciliation passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--auction-archive", required=True, type=Path)
    main(parser.parse_args().auction_archive)
