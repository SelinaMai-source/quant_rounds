"""Bound every data source to the development period before joining it."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from core.round7.contract import FIVE_FEATURES
from core.round40.contract import (
    ALPHA,
    ARCHIVE,
    COL,
    KEY,
    PANEL,
    RISK,
    ROOT,
    digest,
    require,
    save,
)
from core.round40.external import EXPECTED, _manifest, _readonly
from core.round40.target import target_orders

OUT = ROOT / "result/round41"
PRIVATE = OUT / "private"
START = pd.Timestamp("2018-01-02")
END = pd.Timestamp("2023-12-29")
LAST_SIGNAL = pd.Timestamp("2023-12-28")
DAY, ID = KEY
RISK_KEYS = [row[1][:8] for row in EXPECTED if row[0] == "risk"]


def window(file, day, cols, lo=START, hi=END, extra=()):
    require(hi <= END, "Development boundary")
    data = pd.read_parquet(
        file, columns=cols, filters=[(day, ">=", lo), (day, "<=", hi), *extra]
    )
    if day in data:
        require(data[day].between(lo, hi).all(), "Clock outside development")
    return data


def risk_vectors(directory, index):
    require(not directory.resolve().is_relative_to(ROOT), "Outside checkout only")
    _readonly(directory, directory=True)
    checksum, manifest_hash = _manifest(directory, "risk", set())
    result = pd.DataFrame(index=index)
    receipt = {"manifest_sha256": manifest_hash}
    for group, key, h in EXPECTED:
        if group != "risk":
            continue
        path = _readonly(directory / group / (key + ".parquet"))
        require(checksum[key] == digest(path) == h, "Delivery hash changed")
        require(pq.read_schema(path).names == ["date", ID, "value"], "Delivery columns")
        frame = window(path, "date", ["date", ID, "value"], hi=LAST_SIGNAL)
        result[key[:8]] = frame.set_index(["date", ID], verify_integrity=True).value.reindex(
            index
        )
        receipt[key[:8]] = h
    require(np.isfinite(result.values).all(), "Incomplete delivery")
    return result, receipt


def original():
    return window(RISK, DAY, COL, hi=LAST_SIGNAL)


def baseline_trades():
    return window(ARCHIVE / "trades.parquet", "actual_exit_date", None)


def alpha_scores():
    return window(ALPHA, DAY, KEY + ["score"], hi=LAST_SIGNAL)


def panel():
    daily = window(
        PANEL,
        "trade_date",
        ["trade_date", ID, "next1_date", *FIVE_FEATURES, "g0_turnover"],
        hi=LAST_SIGNAL,
        extra=[("next1_date", "<=", END)],
    )
    daily = (
        daily.rename(columns={"trade_date": DAY})
        .set_index(KEY, verify_integrity=True)
        .sort_index()
    )
    labels = window(
        PANEL,
        "trade_date",
        ["trade_date", ID, "actual_exit_date", "label_exit_rule_net"],
        hi=LAST_SIGNAL,
        extra=[("actual_exit_date", "<=", END)],
    )
    labels = labels.rename(columns={"trade_date": DAY}).set_index(KEY, verify_integrity=True)
    require(
        (labels.actual_exit_date <= END).all()
        and (labels.actual_exit_date > labels.index.get_level_values(0)).all(),
        "Maturity",
    )
    return daily.join(labels)


def market_state(p, days):
    quartile = p.g0_turnover.groupby(level=0).rank(pct=True).gt(0.75)
    r = p.label_exit_rule_net
    exit_day = p.actual_exit_date
    ok = r.notna() & exit_day.notna()
    state = pd.DataFrame(index=days)

    def lagged(s):
        return s.reindex(days, fill_value=0).shift(1).rolling(20, min_periods=20).sum()

    n = lagged(ok.groupby(exit_day).sum())
    state["recent_loss_rate"] = lagged((ok & r.lt(-0.05)).groupby(exit_day).sum()) / n.replace(
        0, np.nan
    )
    q = quartile & ok
    size = lagged(q.groupby(exit_day).sum())
    state["recent_high_turnover_n"] = size
    state["recent_high_turnover_net"] = lagged(
        r.where(q, 0).groupby(exit_day).sum()
    ) / size.replace(0, np.nan)
    return state


def prepare(directory):
    PRIVATE.mkdir(parents=True, exist_ok=True)
    p = panel()
    ref = original()
    raw, source = risk_vectors(directory, pd.MultiIndex.from_frame(ref[KEY]))
    plans, audit = target_orders(ref, raw, p.actual_exit_date)
    t = baseline_trades()
    nav = window(ARCHIVE / "nav.parquet", "trade_date", ["trade_date", "total_asset"])
    state = market_state(p, pd.DatetimeIndex(nav.trade_date, name=DAY))
    combined = (
        audit.set_index(KEY)
        .join(p, validate="one_to_one")
        .join(state, on=DAY, validate="many_to_one")
    )
    combined = combined.join(
        t.set_index(KEY)[["ret", "buy_cost", "entry_date"]], validate="one_to_one"
    )
    hit = combined[combined.trigger_half & combined.ret.notna()]
    require(len(hit) == 187 and len(t) == 1501, "Endpoint disagreement")
    np.testing.assert_allclose(hit.ret, hit.label_exit_rule_net, rtol=0, atol=1e-12)
    require(
        hit.actual_exit_date.max() <= END and combined.next1_date.max() <= END, "Late event"
    )
    combined.reset_index().to_parquet(PRIVATE / "second.parquet", index=False)
    plans["P2_HALF"].to_parquet(PRIVATE / "half.parquet", index=False)
    state.reset_index().to_parquet(PRIVATE / "state.parquet", index=False)
    receipt = {
        "reference": "R7_FS01122_DUAL90_10_CLEAN",
        "signals_through": str(ref.signal_date.max().date()),
        "nav_through": str(nav.trade_date.max().date()),
        "completed": len(t),
        "candidate_keys": len(p),
        "orders": len(audit),
        "triggered": int(combined.trigger_half.sum()),
        "affected": len(hit),
        "affected_mean": float(hit.ret.mean()),
        "affected_median": float(hit.ret.median()),
        "sources": source,
        "locked_target_sha256": digest(ROOT / "core/round40/target.py"),
        "last_exit": str(hit.actual_exit_date.max().date()),
        "state_sha256": digest(PRIVATE / "state.parquet"),
        "half_sha256": digest(PRIVATE / "half.parquet"),
        "second_sha256": digest(PRIVATE / "second.parquet"),
    }
    save(OUT / "reference_audit.json", receipt)
    print(receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-factor-dir", type=Path, required=True)
    prepare(parser.parse_args().external_factor_dir)
