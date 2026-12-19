"""Release data by evaluation period. No later observations enter development."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from core.round40.contract import ARCHIVE, KEY, digest, read, require, save
from core.round41.development import END, START
from core.round42.external import inspect, load

from . import buffer, hedge
from .registry import B1, B2, INDEX, OUT, PREVIOUS, PRIVATE, SCENES, SPEC, verify


def closing_prices(full=False):
    sections = ["dev", "holdout"] if full else ["dev"]
    x = pd.concat(
        [
            pd.read_parquet(
                PRIVATE / "index" / f"{INDEX}_{s}.parquet",
                columns=["code", "kline_time", "close"],
            )
            for s in sections
        ]
    )
    require(x.code.eq(INDEX).all(), "Hedge instrument")
    series = x.set_index("kline_time", verify_integrity=True).close.sort_index()
    require(np.isfinite(series).all() and series.gt(0).all(), "Hedge gaps")
    cutoff = buffer.LAST if full else END
    calendar = pd.DatetimeIndex(
        pd.read_parquet(
            ARCHIVE / "nav.parquet",
            columns=["trade_date"],
            filters=[("trade_date", "<=", cutoff)],
        ).trade_date
    )
    require(series.index.equals(calendar), "Unpaired hedge calendar")
    return series


def development_panel(directory):
    source = PREVIOUS["external"]
    require(inspect(directory) == source, "Wrong sealed batch")
    cols = {}
    first = None
    for k in source["factors"]:
        t = pq.read_table(
            directory / (k + ".parquet"), filters=[("date", ">=", START), ("date", "<=", END)]
        )
        dates, ids, v = [t.column(i).combine_chunks() for i in range(3)]
        if first is None:
            require(not dates.null_count and not ids.null_count, "Null keys")
            index = pd.MultiIndex.from_arrays([dates.to_numpy(), ids.to_pandas()], names=KEY)
            require(
                index.is_unique
                and index.is_monotonic_increasing
                and index[-1][0] == END
                and index[0][0] == START,
                "Panel",
            )
            first = dates, ids
        else:
            require(first[0].equals(dates) and first[1].equals(ids), "Inconsistent panel")
        cols[k] = v.to_numpy(zero_copy_only=False)
        require(not np.isinf(cols[k]).any(), "Infinite")
    return pd.DataFrame(cols, index=index, copy=False)


def passes(sharpe, net):
    return bool(sharpe >= 0.80 and net > 0)


def run(directory, full=False):
    verify()
    if full:
        release = read(OUT / "independent_gate.json")
        require(
            release["registered"] == digest(SPEC)
            and release["eligible"]
            and all(digest(OUT / k) == h for k, h in release["evidence"].items()),
            "No independent admission",
        )
    stage = "full" if full else "dev"
    area = PRIVATE / stage
    area.mkdir(parents=True, exist_ok=True)
    prices = closing_prices(full)
    factors = load(directory, PREVIOUS["external"]) if full else development_panel(directory)
    print("Input verified", stage, factors.shape, len(prices), flush=True)
    info = {B1: buffer.run(factors, area, prices.index[-1], SCENES)}
    if not full or B2 in release["eligible"]:
        info[B2] = hedge.run(prices, area, SCENES)
    checks = {}
    plans = {}
    for code, audit in info.items():
        fname = stage + "_" + code + "_receipt.json"
        save(OUT / fname, audit)
        checks[fname] = digest(OUT / fname)
        base = area / "private/accounts" / code
        for scenario, s in audit["scenarios"].items():
            for kind in ["nav", "trades"]:
                require(
                    digest(base / scenario / (kind + ".parquet")) == s[kind + "_sha256"],
                    "Account storage",
                )
            if full and scenario != "FUTURE":
                old = pd.read_parquet(
                    PRIVATE / "dev/private/accounts" / code / scenario / "nav.parquet"
                )
                now = pd.read_parquet(base / scenario / "nav.parquet")
                pd.testing.assert_frame_equal(old, now[now.trade_date <= END], check_exact=True)
        if not full:
            nav = pd.read_parquet(base / "S0/nav.parquet").total_asset
            daily = nav.pct_change(fill_method=None).iloc[1:]
            sr = float(np.sqrt(252) * daily.mean() / daily.std())
            pnl = float(nav.iloc[-1] - nav.iloc[0])
            plans[code] = {"sharpe": sr, "net_pnl": pnl, "passed": passes(sr, pnl)}
    if not full:
        eligible = [c for c in (B1, B2) if plans[c]["passed"]]
        doc = {
            "registered": digest(SPEC),
            "plans": plans,
            "eligible": eligible,
            "mix_source": eligible[0] if eligible else None,
            "status": "ADMITTED" if eligible else "C_BLOCKED",
            "evidence": checks,
        }
        save(OUT / "independent_gate.json", doc)
        print(doc)
    return area


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-factor-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.external_factor_dir)
