"""Frozen scores and event-time transforms. No model is fit in this round."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.round7.blend import fuse_predictions
from core.round7.contract import MARKET_CONTEXT
from core.round7.risk import auction_and_style, compute_daily_allocations, score_top2_days

from .accounts import ordered, top
from .contract import ALPHA, COL, FACTORS, KEY, PANEL, PERIODS, R7, RISK, read, require
from .target import target_orders


def inputs():
    panel = pd.read_parquet(
        PANEL,
        columns=[
            "trade_date",
            "instrument_id",
            "d1_open_gap",
            "label_reject_reason",
            "actual_exit_date",
            "next1_date",
        ],
    ).rename(columns={"trade_date": "signal_date"})
    panel["signal_date"] = pd.to_datetime(panel.signal_date)
    panel["instrument_id"] = panel.instrument_id.astype(str)
    require(not panel.duplicated(KEY).any(), "Panel keys")
    panel = panel.loc[panel.signal_date.le("2026-06-01")].copy()
    x = (
        panel.loc[panel.signal_date.ge(PERIODS["full"][0])]
        .set_index(KEY, verify_integrity=True)
        .sort_index()
    )
    heads = [
        pd.read_parquet(R7 / f"models/{h}/predictions.parquet").rename(
            columns={"score": f"score_{h}"}
        )
        for h in ("five", "ten")
    ]
    alpha = pd.read_parquet(ALPHA)
    pd.testing.assert_frame_equal(
        fuse_predictions(*heads, panel[KEY + ["d1_open_gap"]]),
        alpha,
        check_exact=True,
        check_dtype=False,
    )
    return x, alpha, panel


def opening(x, market):
    # The D+1 auction is used by P1 and historical stress, never by sleeve B selection.
    cal = market.calendar
    entry = x.index.get_level_values(0).map(pd.Series(cal, index=cal).shift(-1))
    require(
        np.array_equal(entry.to_numpy(), pd.to_datetime(x.next1_date).to_numpy()),
        "Entry calendar",
    )
    d1 = pd.MultiIndex.from_arrays([entry, x.index.get_level_values(1)])
    bars = market.market_lookup
    look = bars.reindex(d1).set_axis(x.index)
    close = bars["close"].reindex(x.index)
    gap = look.open / close - 1
    known = (
        look.open.gt(0)
        & np.isfinite(look.open)
        & look.paused.eq(False)
        & look.limit_up.between(0, 99999, inclusive="neither")
    )
    sealed = (look.open + 1e-6 >= look.limit_up - 0.005) & look.limit_up.between(
        0, 99999, inclusive="neither"
    )
    return pd.DataFrame(
        {
            "gap": gap,
            "sealed": sealed.fillna(False),
            "tradable": (known & ~sealed).fillna(False),
        },
        index=x.index,
    )


def blend(base, raw, tradable, weight):
    """Permute just eligible slots. Unique ordinal scores implement ties by instrument id."""
    b = ordered(base).set_index(KEY, verify_integrity=True)
    vec = raw.reindex(b.index)
    ok = tradable.reindex(b.index).fillna(False) & vec.notna().all(axis=1)
    if not ok.any():
        return ordered(base)
    external = (
        vec.loc[ok].groupby(level=0).rank(method="average", pct=True).mean(axis=1, skipna=False)
    )
    core = b.score.loc[ok].groupby(level=0).rank(method="average", pct=True)
    adjusted = ((1 - weight) * core + weight * external).rename("score")
    sorted_names = ordered(adjusted.reset_index())
    require(
        np.array_equal(
            sorted_names.signal_date.to_numpy(), b.index.get_level_values(0)[ok].to_numpy()
        ),
        "Date alignment",
    )
    rows = b.reset_index()
    rows.loc[ok.to_numpy(), "instrument_id"] = sorted_names.instrument_id.to_numpy()
    # Preserve every blocked position, including when the original R7 scores tied.
    rows["score"] = 1.0 - rows.groupby("signal_date").cumcount() / rows.groupby(
        "signal_date"
    ).score.transform("size")
    require(not rows.duplicated(KEY).any(), "Rank collision")
    return rows


class Risk:
    def __init__(self, panel):
        self.scores = auction_and_style(panel)
        self.market = pd.read_parquet(
            MARKET_CONTEXT, columns=["trade_date", "market_up_ratio", "market_limit_count"]
        )
        rules = read(RISK.with_name("report.json"))["rules"]
        self.limits = (rules["style_low_threshold"], rules["auction_high_threshold"])

    def __call__(self, frame):
        days = score_top2_days(frame, None, shared_scores=self.scores)
        state, _ = compute_daily_allocations(days, self.market, frozen_thresholds=self.limits)
        active = state.loc[
            state.allocation_multiplier.gt(0), ["signal_date", "allocation_multiplier"]
        ]
        return ordered(frame.merge(active, on="signal_date", validate="many_to_one")[COL])


def independent(raw):
    complete = raw.dropna(how="any")
    score = (
        complete.groupby(level=0).rank(method="average", pct=True).mean(axis=1, skipna=False)
    )
    return top(score.rename("score").reset_index().assign(allocation_multiplier=1.0))


def strategies(raw, alpha, ref, events, maturity, risk):
    result = {"R7_REF": top(ref)}
    for w, code in [(0.05, "P1_W05"), (0.10, "P1_W10")]:
        result[code] = top(risk(blend(alpha, raw, events.tradable, w)))
    target, audit = target_orders(ref, raw[FACTORS[1:]], maturity)
    for code, frame in target.items():
        result[code] = top(frame)
        pd.testing.assert_frame_equal(
            result[code].groupby("signal_date").head(1).reset_index(drop=True),
            result["R7_REF"].groupby("signal_date").head(1).reset_index(drop=True),
            check_exact=True,
        )
    b = independent(raw)
    outages = raw.isna().all(axis=1).groupby(level=0).all()
    if outages.any():
        backup = result["R7_REF"].loc[lambda f: f.signal_date.isin(outages.index[outages])]
        b = (
            ordered(pd.concat([b, backup], ignore_index=True))
            if not b.empty
            else backup.reset_index(drop=True)
        )
    result["SLEEVE_B_ONLY"] = b
    return result, audit


def shuffled(raw):
    """Within each date, permute the complete vector, keeping all cross-factor dependence."""
    rng = np.random.default_rng(40018)
    permutation = np.arange(len(raw))
    for idx in raw.groupby(level=0, sort=True).indices.values():
        permutation[idx] = rng.permutation(idx)
    permuted = raw.iloc[permutation]
    require(
        np.array_equal(np.sort(permutation), np.arange(len(raw)))
        and permuted.index.get_level_values(0).equals(raw.index.get_level_values(0)),
        "Invalid shuffle",
    )
    return permuted.set_axis(raw.index)
